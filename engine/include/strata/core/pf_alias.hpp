// include/strata/core/pf_alias.hpp - opt-in 0-ULP Prefill & Verifier VRAM aliasing contract (header-only, CPU).
//
// STRATA_PF_ALIAS=1 (opt-in; unset or 0: 100% byte-identical legacy allocation):
//   1. Prefill GDN intra-half aliasing (non-HIP only; disabled on HIP where gdn_conv_recurrence_fused reads qkv
//      and writes y/y_h in one launch): aliases (m.y, m.y_h) onto dead m.qkv via a bounded max-union
//      (-768 MiB off gdn_set at T=32K, -192 MiB at T=8K).
//   2. Prefill QSA intra-half aliasing (disabled under debug STRATA_IDX_FP16_CHECK): aliases early-dead
//      (m.Kc, m.Vc, m.idx_raw, m.q_idx, m.sel_scores) onto post-selection (m.attn_h, m.attn_scratch) via a
//      bounded max-union (-208.5 MiB off qsa_set at T=32K, -52.5 MiB at T=8K). Keeps m.attn strictly OUTSIDE the union so
//      STRATA_SELECT_TWO_PASS, STRATA_SELECT_TWO_PASS_CHECK, and OP-R3/OP-R3v2 LayoutV2 never overlap.
//   3. Prefill m.ple_emb = m.bo (= m.emb): m.ple_emb is uploaded strictly on m.cs/cs at l==1 (after layer 0's
//      gr_write has finished) and fully consumed by l==1 PLE before layer 1 half==0 writes m.bo, in both
//      run_impl and lm_run (-256 MiB at T=32K, -64 MiB at T=8K). Also defaults STRATA_EMB_REUSE_ACCOUNT,
//      STRATA_PF_HC_REGION, and STRATA_PF_GROUP_SCRATCH on (unless explicitly forced to 0).
//   4. Geometry-sized Prefill GEMM_SCRATCH: sizes FP16 dequant scratch to max(C, kQFull) * (N + 64) rounded up
//      to 1M elements (clamped to [16M, 32M]) -> 17M on q4_lite (-30 MiB, or -60 MiB with STRATA_DEQUANT_SIDE),
//      31M on Flash-Next (zero extra splits, 0-ULP).
//   5. STRATA_AUTO_NOBORROW all-resident ring=16 parity: when 100% of experts fit the cache (0 streamed experts),
//      prices owned prefill with ring_override(16) (matching generate.cpp:26338) and 512 MiB extra keep headroom
//      on top of vram_reserve_mib (700 MiB), crossing the zero-loan B=8 prefill cliff on 32 GiB GPUs.
//   6. Verifier::arena_ trim: lazy staging_ allocation via ensure_staging() before stream capture when !ar_on()
//      (+35.1 MiB on q4_lite / +60.9 MiB on Flash-Next when AR=1), plus unioning non-commit per-layer scratch
//      against head_logits_ (+13.8..15.2 MiB at T=16) while keeping ALL commit-live buffers (qkv_L_, h_L_,
//      gate_L_, beta_L_, idx_raw_L_, tail_snap_, hist_snap_, y_dummy_, z_, commit_) and ALL final-head/sampling
//      buffers strictly OUTSIDE the union.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::core {

/// Strict opt-in parser for STRATA_PF_ALIAS (unset, empty, "0", leading '0', or non-numeric -> false).
inline bool pf_alias_parse(const char* env) {
    return env != nullptr && env[0] != '\0' && env[0] != '0' && std::atoi(env) != 0;
}

/// Process-wide STRATA_PF_ALIAS toggle (strictly default OFF).
inline bool pf_alias_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_ALIAS");
        return v != nullptr && v[0] != '0' && pf_alias_parse(v);
    }();
    return on;
}

inline uint64_t pf_alias_align256(uint64_t n) {
    return (n + 255ull) & ~255ull;
}

/// Exact per-take alignment + 256-byte guard matching prefill.cpp's Alloc::take.
inline uint64_t pf_alias_take256(uint64_t n) {
    return (n + 256ull + 255ull) & ~255ull;
}

/// GDN intra-half aliasing (y, y_h) <-> qkv is disabled on HIP because gdn_conv_recurrence_fused reads qkv
/// and writes y/y_h within a single kernel launch.
inline bool pf_alias_gdn_enabled(bool alias_on, bool is_hip) {
    return alias_on && !is_hip;
}

/// QSA intra-half aliasing (Kc, Vc, idx_raw, q_idx, sel_scores) <-> (attn_h, attn_scratch) is disabled under
/// the diagnostic STRATA_IDX_FP16_CHECK tap.
inline bool pf_alias_qsa_enabled(bool alias_on, bool idx_fp16_check) {
    return alias_on && !idx_fp16_check;
}

/// PLE row buffer aliases m.bo (= m.emb): uploaded and consumed strictly at l==1 before layer 1 half==0.
inline bool pf_alias_ple_enabled(bool alias_on) {
    return alias_on;
}

/// Effective STRATA_EMB_REUSE_ACCOUNT decision: explicit env wins; unset defaults to alias_on.
inline bool pf_alias_emb_reuse_account(bool alias_on, const char* emb_env) {
    if (emb_env != nullptr && emb_env[0] != '\0') return emb_env[0] == '1';
    return alias_on;
}

/// Effective STRATA_PF_HC_REGION decision when STRATA_PF_HC_REGION env is unset: legacy_default || alias_on.
inline bool pf_alias_hc_region_default(bool alias_on, bool legacy_default) {
    return legacy_default || alias_on;
}

/// Effective STRATA_PF_GROUP_SCRATCH decision: explicit env wins; unset defaults to alias_on.
inline bool pf_alias_group_scratch_opt(bool alias_on, const char* grp_env) {
    if (grp_env != nullptr && grp_env[0] != '\0') return std::atoi(grp_env) != 0;
    return alias_on;
}

/// Geometry-sized FP16 dequant scratch element count for dense prefill projections.
/// Guarantees N_out * (K_in + 64) <= scratch_elems for every dense weight (0 extra GEMM splits, 0-ULP).
inline int64_t pf_alias_gemm_scratch_elems(bool alias_on, int64_t n_embd, int64_t conv_ch, int64_t q_full,
                                           int64_t default_elems = 32ll << 20) {
    if (!alias_on || n_embd <= 0 || default_elems <= 0) return default_elems;
    const int64_t max_out = (std::max)(conv_ch, q_full);
    if (max_out <= 0) return default_elems;
    const int64_t need = max_out * (n_embd + 64);
    constexpr int64_t kGran = 1ll << 20;
    constexpr int64_t kFloor = 16ll << 20;
    const int64_t rounded = ((need + kGran - 1) / kGran) * kGran;
    return (std::min)(default_elems, (std::max)(kFloor, rounded));
}

/// Exact union size for GDN Phase 1 (`qkv`) vs Phase 2 (`y`, `y_h`).
struct PfGdnUnionLayout {
    uint64_t phase1_bytes = 0;   // qkv
    uint64_t y_off = 0;
    uint64_t y_h_off = 0;
    uint64_t phase2_bytes = 0;   // y + y_h
    uint64_t union_bytes = 0;    // max(phase1, phase2)
};

inline PfGdnUnionLayout pf_alias_gdn_union(uint64_t T, uint64_t C, uint64_t ZV, uint64_t ZV_padded) {
    PfGdnUnionLayout l;
    l.phase1_bytes = pf_alias_take256(T * C * sizeof(float));
    l.y_off = 0;
    l.y_h_off = pf_alias_take256(T * ZV * sizeof(float));
    l.phase2_bytes = l.y_h_off + pf_alias_take256(T * ZV_padded * sizeof(uint16_t));
    l.union_bytes = (std::max)(l.phase1_bytes, l.phase2_bytes);
    return l;
}

/// Exact union size for QSA Phase 1 (`Kc`, `Vc`, `idx_raw`, `q_idx`, `sel_scores`) vs
/// Phase 2 (`attn_h`, `attn_scratch`). `m.attn` stays strictly outside this union.
struct PfQsaUnionLayout {
    uint64_t kc_off = 0;
    uint64_t vc_off = 0;
    uint64_t idx_raw_off = 0;
    uint64_t q_idx_off = 0;
    uint64_t sel_scores_off = 0;
    uint64_t phase1_bytes = 0;
    uint64_t attn_h_off = 0;
    uint64_t attn_scratch_off = 0;
    uint64_t phase2_bytes = 0;
    uint64_t union_bytes = 0;
};

inline PfQsaUnionLayout pf_alias_qsa_union(uint64_t T, uint64_t kKvW, uint64_t kIdxK, uint64_t kIdxQW,
                                           uint64_t ZV_padded, uint64_t sel_batch, uint64_t max_blocks,
                                           uint64_t attn_batch, uint64_t attn_scratch_floats) {
    PfQsaUnionLayout l;
    uint64_t u1 = 0;
    l.kc_off = u1;          u1 += pf_alias_take256(T * kKvW * sizeof(float));
    l.vc_off = u1;          u1 += pf_alias_take256(T * kKvW * sizeof(float));
    l.idx_raw_off = u1;     u1 += pf_alias_take256(T * kIdxK * sizeof(float));
    l.q_idx_off = u1;       u1 += pf_alias_take256(T * kIdxQW * sizeof(float));
    l.sel_scores_off = u1;  u1 += pf_alias_take256(sel_batch * max_blocks * sizeof(float));
    l.phase1_bytes = u1;

    uint64_t u2 = 0;
    l.attn_h_off = u2;       u2 += pf_alias_take256(T * ZV_padded * sizeof(uint16_t));
    l.attn_scratch_off = u2; u2 += pf_alias_take256(attn_batch * attn_scratch_floats * sizeof(float));
    l.phase2_bytes = u2;

    l.union_bytes = (std::max)(l.phase1_bytes, l.phase2_bytes);
    return l;
}

/// STRATA_AUTO_NOBORROW all-resident ring override and keep-free headroom (on top of vram_reserve_mib).
inline int pf_alias_noborrow_ring_override(bool alias_on, bool all_experts_fit = true) {
    return (alias_on && all_experts_fit) ? 16 : 0;
}

/// STRATA_AUTO_NOBORROW safe automatic keep-free headroom on top of vram_reserve_mib + post_cache_extra_b.
/// Legacy stock keeps 3072 MiB; under STRATA_PF_ALIAS=1, base_room_mib already subtracts vram_reserve_mib
/// (700 MiB on Linux discrete; larger WDDM floor on Windows) and pf_alias_noborrow_room_mib deducts
/// post_cache_extra_b (~263+ MiB), so only add extra headroom if vram_reserve_mib < 512 MiB to preserve
/// a hard >= 512 MiB + post_cache floor without double-counting reserves.
inline int64_t pf_alias_noborrow_keep_mib(bool alias_on, int vram_reserve_mib = 0) {
    if (!alias_on) return 3072;
    const int64_t res = vram_reserve_mib > 0 ? (int64_t) vram_reserve_mib : 0;
    return res >= 512 ? 0 : (512 - res);
}

/// Effective free room (MiB) for STRATA_AUTO_NOBORROW: under STRATA_PF_ALIAS=1, deducts post_cache_extra_b
/// (MTP bind + late-alloc reservation) so the tighter 512 MiB keep floor never starves post-cache allocations.
inline int64_t pf_alias_noborrow_room_mib(bool alias_on, int64_t base_room_mib, int64_t post_cache_extra_bytes) {
    if (!alias_on || post_cache_extra_bytes <= 0) return base_room_mib;
    return base_room_mib - (post_cache_extra_bytes >> 20);
}

/// Verifier::arena_ policies under STRATA_PF_ALIAS=1.
/// Defer staging_ ONLY when all_resident is true (where staging_ is unused and saves 35.1..60.9 MiB).
/// On partial-VRAM caches (!all_resident), allocate staging_ eagerly inside Verifier::arena_ to avoid a
/// phantom startup-to-request-1 VRAM drop and eliminate mid-request OOM risk on the first doorbell capture.
inline bool pf_alias_verify_lazy_staging(bool alias_on, bool all_resident = true) {
    return alias_on && all_resident;
}

inline bool pf_alias_verify_head_union(bool alias_on) {
    return alias_on;
}

/// Exact union size for Verifier non-commit per-layer scratch (Phase A) vs head_logits_ (Phase B).
inline uint64_t pf_alias_verify_union_bytes(uint64_t phase_a_bytes, uint64_t head_logits_bytes) {
    return (std::max)(pf_alias_align256(phase_a_bytes), pf_alias_align256(head_logits_bytes));
}

}  // namespace strata::core
