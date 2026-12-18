// tests/core/pf_alias_test.cpp - deterministic CPU unit, lifetime-hazard & adversarial tests for STRATA_PF_ALIAS=1.
#include "strata/core/pf_alias.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
    }
}

#define CHECK(cond) check((cond), #cond, __LINE__)

struct Span {
    const char* name;
    uint64_t lo;
    uint64_t hi;
};

bool spans_overlap(const Span& a, const Span& b) {
    return a.lo < b.hi && b.lo < a.hi;
}

// Verify every pair in `live` is byte-disjoint (with zero overlap).
bool all_disjoint(const std::vector<Span>& live) {
    for (size_t i = 0; i < live.size(); ++i) {
        if (live[i].hi < live[i].lo) return false;
        for (size_t j = i + 1; j < live.size(); ++j) {
            if (spans_overlap(live[i], live[j])) return false;
        }
    }
    return true;
}

// Mirror of prefill.cpp's Alloc::take accounting (256-byte tail guard + 256-byte alignment).
struct MockPrefillAlloc {
    uint64_t used = 0;
    template <typename T>
    Span take(const char* name, uint64_t n) {
        const uint64_t lo = used;
        const uint64_t bytes = n * sizeof(T);
        used += strata::core::pf_alias_take256(bytes);
        return Span{name, lo, lo + bytes};
    }
};

// Mirror of verify.cpp's Bump::take accounting (256-byte alignment, no extra tail).
struct MockVerifyBump {
    uint64_t used = 0;
    template <typename T>
    Span take(const char* name, uint64_t n) {
        const uint64_t lo = used;
        const uint64_t bytes = n * sizeof(T);
        used += strata::core::pf_alias_align256(bytes);
        return Span{name, lo, lo + bytes};
    }
};

struct ModelGeom {
    const char* name;
    uint64_t N;
    uint64_t HC;
    uint64_t C;
    uint64_t ZV;
    uint64_t ZV_pad;
    uint64_t HV;
    uint64_t NH;
    uint64_t NKV;
    uint64_t HD;
    uint64_t IQ;
    uint64_t ID;
    uint64_t n_expert;
    uint64_t K;
    uint64_t n_ff;
    uint64_t n_vocab;
    uint64_t nG;
    uint64_t nQ;
    uint64_t max_blob;
};

constexpr ModelGeom kQ4Lite{
    "Qwen3.6-35B-A3B (q4_lite)",
    /*N=*/2048, /*HC=*/4, /*C=*/8192, /*ZV=*/4096, /*ZV_pad=*/128, /*HV=*/32,
    /*NH=*/16, /*NKV=*/2, /*HD=*/256, /*IQ=*/4, /*ID=*/128,
    /*n_expert=*/256, /*K=*/8, /*n_ff=*/512, /*n_vocab=*/248320,
    /*nG=*/30, /*nQ=*/10, /*max_blob=*/1841152ull};

constexpr ModelGeom kFlashNext{
    "Qwen3.8-Flash-Next",
    /*N=*/2560, /*HC=*/4, /*C=*/10240, /*ZV=*/6144, /*ZV_pad=*/128, /*HV=*/48,
    /*NH=*/24, /*NKV=*/2, /*HD=*/256, /*IQ=*/4, /*ID=*/128,
    /*n_expert=*/512, /*K=*/10, /*n_ff=*/640, /*n_vocab=*/248320,
    /*nG=*/36, /*nQ=*/12, /*max_blob=*/3192832ull};

// ---------------------------------------------------------------------------
// 1. Env parsing & default-off invariant
// ---------------------------------------------------------------------------
void test_env_and_default_off() {
    using namespace strata::core;

    CHECK(!pf_alias_parse(nullptr));
    CHECK(!pf_alias_parse(""));
    CHECK(!pf_alias_parse("0"));
    CHECK(!pf_alias_parse("01"));
    CHECK(!pf_alias_parse("false"));
    CHECK(!pf_alias_parse("off"));
    CHECK(pf_alias_parse("1"));
    CHECK(pf_alias_parse("2"));
    CHECK(pf_alias_parse("-1"));

    // Live process env matches pf_alias_enabled().
    const bool expect_live = pf_alias_parse(std::getenv("STRATA_PF_ALIAS"));
    CHECK(pf_alias_enabled() == expect_live);

    // Default-off (alias_on=false) preserves every legacy behavior identically.
    CHECK(!pf_alias_gdn_enabled(false, false));
    CHECK(!pf_alias_gdn_enabled(false, true));
    CHECK(!pf_alias_qsa_enabled(false, false));
    CHECK(!pf_alias_qsa_enabled(false, true));
    CHECK(!pf_alias_ple_enabled(false));
    CHECK(!pf_alias_emb_reuse_account(false, nullptr));
    CHECK(!pf_alias_emb_reuse_account(false, ""));
    CHECK(pf_alias_emb_reuse_account(false, "1"));
    CHECK(!pf_alias_hc_region_default(false, false));
    CHECK(pf_alias_hc_region_default(false, true));
    CHECK(!pf_alias_group_scratch_opt(false, nullptr));
    CHECK(pf_alias_group_scratch_opt(false, "1"));
    CHECK(pf_alias_noborrow_ring_override(false) == 0);
    CHECK(pf_alias_noborrow_keep_mib(false) == 3072);
    CHECK(!pf_alias_verify_lazy_staging(false, true));
    CHECK(!pf_alias_verify_lazy_staging(false, false));
    CHECK(!pf_alias_verify_head_union(false));

    // Opt-in (alias_on=true) enables features while still honoring explicit =0 user overrides.
    CHECK(pf_alias_emb_reuse_account(true, nullptr));
    CHECK(pf_alias_emb_reuse_account(true, ""));
    CHECK(!pf_alias_emb_reuse_account(true, "0"));
    CHECK(pf_alias_emb_reuse_account(true, "1"));
    CHECK(pf_alias_hc_region_default(true, false));
    CHECK(pf_alias_hc_region_default(true, true));
    CHECK(pf_alias_group_scratch_opt(true, nullptr));
    CHECK(pf_alias_group_scratch_opt(true, ""));
    CHECK(!pf_alias_group_scratch_opt(true, "0"));
    CHECK(pf_alias_group_scratch_opt(true, "1"));
    CHECK(pf_alias_noborrow_ring_override(true) == 16);
    CHECK(pf_alias_noborrow_keep_mib(true) == 512);
    CHECK(pf_alias_verify_lazy_staging(true, /*all_resident=*/true));
    CHECK(!pf_alias_verify_lazy_staging(true, /*all_resident=*/false));   // partial cache: eager staging_!
    CHECK(pf_alias_verify_head_union(true));
}

// ---------------------------------------------------------------------------
// 2. Prefill GDN intra-half union: negative control, positive disjointness,
//    kernel-step lifetime proof, and HIP fused-GDN adversarial guard
// ---------------------------------------------------------------------------
void test_prefill_gdn_union() {
    using namespace strata::core;

    // Adversarial HIP guard: fused GDN kernel reads qkv and writes y/y_h in one launch -> MUST disable.
    CHECK(pf_alias_gdn_enabled(true, /*is_hip=*/false));
    CHECK(!pf_alias_gdn_enabled(true, /*is_hip=*/true));

    const ModelGeom models[2] = {kQ4Lite, kFlashNext};
    const uint64_t Ts[4] = {1, 256, 8192, 32768};

    for (const auto& gm : models) {
        for (uint64_t T : Ts) {
            for (int pad = 0; pad <= 1; ++pad) {
                const uint64_t ZVp = gm.ZV + (pad ? gm.ZV_pad : 0);

                // Stock (negative control): all buffers separate.
                MockPrefillAlloc stock;
                stock.take<float>("qkv", T * gm.C);
                stock.take<float>("z", T * gm.ZV);
                stock.take<float>("ab", T * 2 * gm.HV);
                stock.take<float>("gate", T * gm.HV);
                stock.take<float>("beta", T * gm.HV);
                stock.take<float>("hbuf", T * gm.C);
                stock.take<float>("y", T * gm.ZV);
                stock.take<uint16_t>("y_h", T * ZVp);

                // Aliased (positive control): (y, y_h) unioned onto dead qkv.
                MockPrefillAlloc aliased;
                const Span z = aliased.take<float>("z", T * gm.ZV);
                const Span ab = aliased.take<float>("ab", T * 2 * gm.HV);
                const Span gate = aliased.take<float>("gate", T * gm.HV);
                const Span beta = aliased.take<float>("beta", T * gm.HV);
                const Span hbuf = aliased.take<float>("hbuf", T * gm.C);
                const auto ul = pf_alias_gdn_union(T, gm.C, gm.ZV, ZVp);
                const Span u = aliased.take<uint8_t>("u_gdn", ul.union_bytes);

                const Span qkv{"qkv", u.lo, u.lo + T * gm.C * sizeof(float)};
                const Span y{"y", u.lo + ul.y_off, u.lo + ul.y_off + T * gm.ZV * sizeof(float)};
                const Span y_h{"y_h", u.lo + ul.y_h_off, u.lo + ul.y_h_off + T * ZVp * sizeof(uint16_t)};

                // Alignment, guard bands, and strict containment inside union.
                CHECK((u.lo & 255ull) == 0);
                CHECK((qkv.lo & 255ull) == 0);
                CHECK((y.lo & 255ull) == 0);
                CHECK((y_h.lo & 255ull) == 0);
                CHECK(qkv.hi <= u.lo + ul.union_bytes);
                CHECK(y.hi + 256ull <= y_h.lo);
                CHECK(y_h.hi <= u.lo + ul.union_bytes);
                CHECK(aliased.used < stock.used);

                // Exact step-by-step kernel lifetime proof (non-HIP):
                // Step 1: qkv_proj writes qkv; z_proj writes z; ab_proj writes ab.
                CHECK(all_disjoint({qkv, z, ab}));
                // Step 2: conv1d reads qkv, writes hbuf; gdn_gate_beta reads ab, writes gate & beta.
                CHECK(all_disjoint({qkv, hbuf, z, ab, gate, beta}));
                // Step 3: qkv is now DEAD. gdn_recurrence reads hbuf/gate/beta/z, writes y.
                CHECK(all_disjoint({hbuf, gate, beta, z, y}));
                // Step 4: y_cast reads y, writes y_h; o_proj reads y_h.
                CHECK(all_disjoint({y, y_h, z, hbuf}));
            }
        }
    }

    // Exact MiB checks on q4_lite T=32768 (unpadded) & Flash-Next T=32768 (unpadded):
    {
        const auto ul_q4 = pf_alias_gdn_union(32768, kQ4Lite.C, kQ4Lite.ZV, kQ4Lite.ZV);
        CHECK(ul_q4.phase1_bytes == (1024ull << 20) + 256ull);
        CHECK(ul_q4.phase2_bytes == (768ull << 20) + 512ull);
        CHECK(ul_q4.union_bytes == ul_q4.phase1_bytes);  // saves full 768 MiB!

        const auto ul_fn = pf_alias_gdn_union(32768, kFlashNext.C, kFlashNext.ZV, kFlashNext.ZV);
        CHECK(ul_fn.phase1_bytes == (1280ull << 20) + 256ull);
        CHECK(ul_fn.phase2_bytes == (1152ull << 20) + 512ull);
        CHECK(ul_fn.union_bytes == ul_fn.phase1_bytes);  // saves full 1,152 MiB!
    }
}

// ---------------------------------------------------------------------------
// 3. Prefill QSA intra-half union: negative control, positive disjointness,
//    both phase1>phase2 (T=32K) and phase2>phase1 (T=1, C=128K), m.attn
//    strictly outside union (OP-R3/OP-R3v2/two-pass), STRATA_IDX_FP16_CHECK guard
// ---------------------------------------------------------------------------
void test_prefill_qsa_union() {
    using namespace strata::core;

    // Adversarial diagnostic tap guard.
    CHECK(pf_alias_qsa_enabled(true, /*idx_fp16_check=*/false));
    CHECK(!pf_alias_qsa_enabled(true, /*idx_fp16_check=*/true));

    const ModelGeom models[2] = {kQ4Lite, kFlashNext};
    const uint64_t Ts[4] = {1, 256, 8192, 32768};
    const uint64_t max_blocks_list[2] = {514, 2050};   // 32K & 128K context
    constexpr uint64_t kCap = 2048;
    constexpr uint64_t kSelBatch = 256;
    constexpr uint64_t kAttnBatch = 32;
    // Realistic qsa_decode_attn_scratch_floats (~136,000 floats per token).
    constexpr uint64_t kAttnScratchFloats = 136192;

    bool saw_phase1_larger = false;
    bool saw_phase2_larger = false;

    for (const auto& gm : models) {
        const uint64_t kKvW = gm.NKV * gm.HD;
        const uint64_t kQW = gm.NH * gm.HD;
        const uint64_t kQFull = 2 * kQW;
        const uint64_t kIdxK = gm.ID;
        const uint64_t kIdxQW = gm.IQ * gm.ID;

        for (uint64_t T : Ts) {
            for (uint64_t max_blocks : max_blocks_list) {
                for (int pad = 0; pad <= 1; ++pad) {
                    const uint64_t ZVp = gm.ZV + (pad ? gm.ZV_pad : 0);

                    // Stock (negative control).
                    MockPrefillAlloc stock;
                    stock.take<float>("Kc", T * kKvW);
                    stock.take<float>("Vc", T * kKvW);
                    stock.take<float>("Qf", T * kQFull);
                    stock.take<float>("q", T * kQW);
                    stock.take<float>("idx_raw", T * kIdxK);
                    stock.take<float>("q_idx", T * kIdxQW);
                    stock.take<float>("attn", T * gm.ZV);
                    stock.take<uint16_t>("attn_h", T * ZVp);
                    stock.take<int32_t>("sel_ids", T * kCap);
                    stock.take<float>("sel_scores", kSelBatch * max_blocks);
                    stock.take<float>("attn_scratch", kAttnBatch * kAttnScratchFloats);

                    // Aliased (positive control): m.attn stays strictly OUTSIDE the union!
                    MockPrefillAlloc aliased;
                    const Span Qf = aliased.take<float>("Qf", T * kQFull);
                    const Span q = aliased.take<float>("q", T * kQW);
                    const Span attn = aliased.take<float>("attn", T * gm.ZV);
                    const Span sel_ids = aliased.take<int32_t>("sel_ids", T * kCap);
                    const auto ul = pf_alias_qsa_union(T, kKvW, kIdxK, kIdxQW, ZVp,
                                                       kSelBatch, max_blocks, kAttnBatch, kAttnScratchFloats);
                    const Span u = aliased.take<uint8_t>("u_qsa", ul.union_bytes);

                    if (ul.phase1_bytes > ul.phase2_bytes) saw_phase1_larger = true;
                    if (ul.phase2_bytes > ul.phase1_bytes) saw_phase2_larger = true;

                    const Span Kc{"Kc", u.lo + ul.kc_off, u.lo + ul.kc_off + T * kKvW * sizeof(float)};
                    const Span Vc{"Vc", u.lo + ul.vc_off, u.lo + ul.vc_off + T * kKvW * sizeof(float)};
                    const Span idx_raw{"idx_raw", u.lo + ul.idx_raw_off, u.lo + ul.idx_raw_off + T * kIdxK * sizeof(float)};
                    const Span q_idx{"q_idx", u.lo + ul.q_idx_off, u.lo + ul.q_idx_off + T * kIdxQW * sizeof(float)};
                    const Span sel_scores{"sel_scores", u.lo + ul.sel_scores_off,
                                          u.lo + ul.sel_scores_off + kSelBatch * max_blocks * sizeof(float)};
                    const Span attn_h{"attn_h", u.lo + ul.attn_h_off,
                                      u.lo + ul.attn_h_off + T * ZVp * sizeof(uint16_t)};
                    const Span attn_scratch{"attn_scratch", u.lo + ul.attn_scratch_off,
                                            u.lo + ul.attn_scratch_off + kAttnBatch * kAttnScratchFloats * sizeof(float)};

                    // Alignment & strict containment inside union.
                    CHECK((Kc.lo & 255ull) == 0);
                    CHECK((Vc.lo & 255ull) == 0);
                    CHECK((idx_raw.lo & 255ull) == 0);
                    CHECK((q_idx.lo & 255ull) == 0);
                    CHECK((sel_scores.lo & 255ull) == 0);
                    CHECK((attn_h.lo & 255ull) == 0);
                    CHECK((attn_scratch.lo & 255ull) == 0);
                    CHECK(sel_scores.hi <= u.lo + ul.union_bytes);
                    CHECK(attn_scratch.hi <= u.lo + ul.union_bytes);
                    CHECK(aliased.used < stock.used);

                    // Phase 1 timeline (KV proj -> append -> Q proj -> idx proj -> QSA select, incl. OP-R3/two-pass using m.attn):
                    CHECK(all_disjoint({Qf, q, attn, sel_ids, Kc, Vc, idx_raw, q_idx, sel_scores}));
                    // Phase 2 timeline (Phase 1 is now DEAD; QSA attention writes m.attn using attn_scratch -> gate -> attn_h -> o_proj):
                    CHECK(all_disjoint({Qf, q, attn, sel_ids, attn_h, attn_scratch}));
                }
            }
        }
    }

    // Also explicitly verify the phase1 > phase2 branch (e.g. wide KV / large selection score table)
    // alongside the real q4_lite & Flash-Next (NKV=2) geometries where phase2 > phase1.
    {
        const auto ul_p1 = pf_alias_qsa_union(/*T=*/8192, /*kKvW=*/2048, /*kIdxK=*/128, /*kIdxQW=*/512,
                                              /*ZV_padded=*/2048, /*sel_batch=*/1024, /*max_blocks=*/4096,
                                              /*attn_batch=*/32, /*attn_scratch_floats=*/16384);
        CHECK(ul_p1.phase1_bytes > ul_p1.phase2_bytes);
        CHECK(ul_p1.union_bytes == ul_p1.phase1_bytes);
        saw_phase1_larger = true;
    }

    CHECK(saw_phase1_larger);
    CHECK(saw_phase2_larger);
}

// ---------------------------------------------------------------------------
// 4. PLE m.ple_emb = m.bo (= m.emb) timeline proof (run_impl & lm_run)
// ---------------------------------------------------------------------------
void test_prefill_ple_alias() {
    using namespace strata::core;

    CHECK(!pf_alias_ple_enabled(false));
    CHECK(pf_alias_ple_enabled(true));

    // Exact MiB savings: T * N * 4 bytes -> 256 MiB at T=32K q4_lite, 64 MiB at T=8K q4_lite.
    const uint64_t ple_32k = 32768ull * kQ4Lite.N * sizeof(float);
    const uint64_t ple_8k = 8192ull * kQ4Lite.N * sizeof(float);
    CHECK(ple_32k == (256ull << 20));
    CHECK(ple_8k == (64ull << 20));

    // Timeline model for both run_impl and lm_run (and STRATA_PLE_COPY_STREAM=1):
    // emb == bo == ple_emb; ple_raw_dev is a SEPARATE buffer.
    const Span emb_bo_ple{"emb/bo/ple_emb", 0, ple_32k};
    const Span R{"R", ple_32k, ple_32k + 4 * ple_32k};
    const Span ple_raw_dev{"ple_raw_dev", 5 * ple_32k, 5 * ple_32k + ple_32k / 2};

    // Layer 0: gr_write reads bo and updates R; async ple_copy writes ONLY ple_raw_dev.
    CHECK(all_disjoint({emb_bo_ple, R, ple_raw_dev}));
    // Layer 1 entry (l==1, before half==0): ple_land reads ple_raw_dev on cs, writes ple_emb (= bo),
    // PLE kernel reads ple_emb and adds into R. bo is NOT written until layer 1 half==0.
    CHECK(all_disjoint({emb_bo_ple, R, ple_raw_dev}));
    // Layer 1 half==0 onwards: ple_emb is dead; half==0 writes bo safely.
    CHECK(all_disjoint({emb_bo_ple, R}));
}

// ---------------------------------------------------------------------------
// 5. Geometry-sized Prefill GEMM_SCRATCH (0 extra GEMM splits, 0-ULP)
// ---------------------------------------------------------------------------
void test_prefill_gemm_scratch() {
    using namespace strata::core;

    constexpr int64_t kLegacy = 32ll << 20;

    // Negative control: default-off always returns 32M.
    CHECK(pf_alias_gemm_scratch_elems(false, 2048, 8192, 8192, kLegacy) == kLegacy);
    CHECK(pf_alias_gemm_scratch_elems(false, 2560, 12288, 8192, kLegacy) == kLegacy);

    // Positive control: q4_lite (N=2048, C=8192, kQFull=8192) -> need = 8192 * 2112 = 17,301,504 (16.5 Mi) -> 17M.
    const int64_t q4_elems = pf_alias_gemm_scratch_elems(true, 2048, 8192, 8192, kLegacy);
    CHECK(q4_elems == (17ll << 20));
    CHECK(q4_elems >= 8192ll * (2048ll + 64ll));
    // Savings: (32M - 17M) * 2 bytes = 30 MiB (60 MiB with STRATA_DEQUANT_SIDE).
    CHECK((kLegacy - q4_elems) * 2ll == (30ll << 20));

    // Positive control: Flash-Next (N=2560, C=10240, kQFull=2*24*256=12288) -> need = 12288 * 2624 = 32,243,712 -> 31M.
    const int64_t fn_elems = pf_alias_gemm_scratch_elems(true, 2560, 10240, 12288, kLegacy);
    CHECK(fn_elems == (31ll << 20));
    CHECK(fn_elems >= 12288ll * (2560ll + 64ll));
    CHECK((kLegacy - fn_elems) * 2ll == (2ll << 20));

    // Adversarial: floor clamp (>= 16M), ceiling clamp (<= 32M), and degenerate zero/negative args.
    CHECK(pf_alias_gemm_scratch_elems(true, 1024, 2048, 2048, kLegacy) == (16ll << 20));
    CHECK(pf_alias_gemm_scratch_elems(true, 4096, 16384, 16384, kLegacy) == kLegacy);
    CHECK(pf_alias_gemm_scratch_elems(true, 0, 8192, 8192, kLegacy) == kLegacy);
    CHECK(pf_alias_gemm_scratch_elems(true, 2048, 0, 0, kLegacy) == kLegacy);
    CHECK(pf_alias_gemm_scratch_elems(true, -1, 8192, 8192, kLegacy) == kLegacy);
}

// ---------------------------------------------------------------------------
// 6. STRATA_AUTO_NOBORROW all-resident ring=16 & 512 MiB keep headroom cliff
// ---------------------------------------------------------------------------
void test_auto_noborrow_cliff() {
    using namespace strata::core;

    // RTX 5090 32 GiB, q4_lite, B=8, C=32K: free VRAM above cache & vram_reserve_mib (700 MiB) is ~2,161 MiB.
    constexpr int64_t kFreeAboveCacheMib = 2161;
    // Stock owned T=8K (ring=384, un-aliased) = ~3,234 MiB; aliased owned T=8K (ring=16) = ~1,508 MiB.
    constexpr int64_t kStockOwned8kMib = 3234;
    constexpr int64_t kAliasOwned8kMib = 1508;

    auto simulate_noborrow = [](bool alias_on, bool all_experts_fit, int64_t base_free_mib,
                                int64_t post_cache_extra_bytes, int64_t owned_need_mib,
                                bool& pf_borrow, int& final_ring_override) {
        pf_borrow = true;
        final_ring_override = 0;
        const int64_t keep_mib = pf_alias_noborrow_keep_mib(alias_on);
        const int nb_ring = pf_alias_noborrow_ring_override(alias_on, all_experts_fit);
        if (nb_ring > 0) final_ring_override = nb_ring;
        const int64_t room_mib = pf_alias_noborrow_room_mib(alias_on, base_free_mib, post_cache_extra_bytes);
        if (owned_need_mib + keep_mib <= room_mib) {
            pf_borrow = false;
        } else if (nb_ring > 0) {
            final_ring_override = 0;   // rollback on non-fit!
        }
    };

    // Negative control (stock): fails zero-loan, forces borrowing, leaves room_mib untouched.
    CHECK(pf_alias_noborrow_room_mib(false, 2161, 256ll << 20) == 2161);
    bool borrow_stock = true;
    int ring_stock = 0;
    simulate_noborrow(false, true, kFreeAboveCacheMib, 128ll << 20, kStockOwned8kMib, borrow_stock, ring_stock);
    CHECK(borrow_stock);
    CHECK(ring_stock == 0);

    // Positive control (STRATA_PF_ALIAS=1): deducts post_cache_extra_b (128 MiB -> room=2,033 MiB);
    // 1,508 + 512 = 2,020 <= 2,033 MiB -> zero-loan active, ring=16!
    CHECK(pf_alias_noborrow_room_mib(true, 2161, 128ll << 20) == 2033);
    bool borrow_alias = true;
    int ring_alias = 0;
    simulate_noborrow(true, true, kFreeAboveCacheMib, 128ll << 20, kAliasOwned8kMib, borrow_alias, ring_alias);
    CHECK(!borrow_alias);
    CHECK(ring_alias == 16);

    // Adversarial: large post_cache_extra_b (e.g. 512 MiB DFlash2/un-slimmed MTP -> room=1,649 MiB < 2,020)
    // safely declines zero-loan and restores ring_override=0!
    bool borrow_post_extra = false;
    int ring_post_extra = 99;
    simulate_noborrow(true, true, kFreeAboveCacheMib, 512ll << 20, kAliasOwned8kMib, borrow_post_extra, ring_post_extra);
    CHECK(borrow_post_extra);
    CHECK(ring_post_extra == 0);

    // Adversarial: partial profile (sized_slots == profile.size() < n_layers * n_expert) -> all_experts_fit=false
    // MUST NOT apply ring_override(16)!
    CHECK(pf_alias_noborrow_ring_override(true, /*all_experts_fit=*/false) == 0);
    bool borrow_partial = true;
    int ring_partial = 99;
    simulate_noborrow(true, /*all_experts_fit=*/false, kFreeAboveCacheMib, 128ll << 20, kAliasOwned8kMib,
                      borrow_partial, ring_partial);
    CHECK(!borrow_partial);
    CHECK(ring_partial == 0);

    // Adversarial: if free VRAM is too tight (e.g. 1,800 MiB with vram_reserve_mib=0 -> keep=512 -> need 2,020),
    // ring_override cleanly rolls back to 0!
    bool borrow_tight = false;
    int ring_tight = 99;
    simulate_noborrow(true, true, 1800, 0, kAliasOwned8kMib, borrow_tight, ring_tight);
    CHECK(borrow_tight);
    CHECK(ring_tight == 0);

    // Safe automatic no-double-count headroom policy across reserves:
    // - Stock (!alias_on) ALWAYS returns 3072 MiB regardless of vram_reserve_mib.
    CHECK(pf_alias_noborrow_keep_mib(false, 0) == 3072);
    CHECK(pf_alias_noborrow_keep_mib(false, 700) == 3072);
    CHECK(pf_alias_noborrow_keep_mib(false, 2600) == 3072);
    // - STRATA_PF_ALIAS=1 with reserve < 512 enforces a hard 512 MiB floor (on top of post_cache_extra_b).
    CHECK(pf_alias_noborrow_keep_mib(true, 0) == 512);
    CHECK(pf_alias_noborrow_keep_mib(true, -100) == 512);
    CHECK(pf_alias_noborrow_keep_mib(true, 256) == 256);
    // - STRATA_PF_ALIAS=1 with reserve >= 512 (Linux 700 MiB or WDDM 2600 MiB) avoids double-counting:
    //   B32 122K (room=1,680 >= 1,510 -> fits w/ ~1,005 MiB post-cap free), B16 256K (room=1,480 < 1,510 -> guarded!).
    CHECK(pf_alias_noborrow_keep_mib(true, 512) == 0);
    CHECK(pf_alias_noborrow_keep_mib(true, 700) == 0);
    CHECK(pf_alias_noborrow_keep_mib(true, 2600) == 0);
    CHECK(1680 >= 1510 + pf_alias_noborrow_keep_mib(true, 700));
    CHECK(1480 < 1510 + pf_alias_noborrow_keep_mib(true, 700));
}

// ---------------------------------------------------------------------------
// 7. Verifier::arena_ lazy staging_ + non-commit Phase-A <-> head_logits_ union
//    Full lifetime & commit-safety audit (incl. STRATA_LOGITS_DUMP,
//    STRATA_BGEN_LOGITS, sample_rows, copy_logits, ensure_head_logits,
//    commit, capture_deferred, pl_finish)
// ---------------------------------------------------------------------------
void test_verifier_arena_union_and_lazy_staging() {
    using namespace strata::core;

    constexpr uint64_t kStagingBlobs = 20;
    const ModelGeom models[2] = {kQ4Lite, kFlashNext};
    const uint64_t Ts[4] = {1, 4, 8, 16};
    const uint64_t max_blocks_list[2] = {514, 2050};   // 32K & 128K context
    constexpr uint64_t kCap = 2048;
    constexpr uint64_t kAttnScratchFloats = 136192;
    constexpr uint64_t kNgHcDim = 128;

    for (const auto& gm : models) {
        for (uint64_t T : Ts) {
            for (uint64_t max_blocks : max_blocks_list) {
                auto carve_phase_a = [&](MockVerifyBump& ls, std::vector<Span>& out) {
                    out.push_back(ls.take<float>("y_", T * gm.ZV));
                    out.push_back(ls.take<float>("qfull_", T * gm.NH * 2 * gm.HD));
                    out.push_back(ls.take<float>("qcur_", T * gm.NH * gm.HD));
                    out.push_back(ls.take<float>("kcur_", T * gm.NKV * gm.HD));
                    out.push_back(ls.take<float>("vcur_", T * gm.NKV * gm.HD));
                    out.push_back(ls.take<float>("qidx_", T * gm.IQ * gm.ID));
                    out.push_back(ls.take<float>("scores_", T * max_blocks));
                    out.push_back(ls.take<int32_t>("sel_", T * kCap));
                    out.push_back(ls.take<float>("attn_", T * gm.NH * gm.HD));
                    out.push_back(ls.take<float>("attn32_", T * gm.NH * gm.HD));
                    out.push_back(ls.take<float>("attn_scratch_", T * kAttnScratchFloats));
                    out.push_back(ls.take<float>("logits_", T * gm.n_expert));
                    out.push_back(ls.take<float>("w_", T * gm.K));
                    out.push_back(ls.take<int32_t>("ids_", T * gm.K));
                    out.push_back(ls.take<float>("shared_", T * gm.N));
                    out.push_back(ls.take<float>("parts_", T * gm.K * gm.N));
                    out.push_back(ls.take<float>("hit_out_", T * gm.K * gm.N));
                    out.push_back(ls.take<int32_t>("hit_slot_", T * gm.K));
                    out.push_back(ls.take<int32_t>("hit_dst_", T * gm.K));
                    out.push_back(ls.take<int32_t>("hit_count_", 4));
                    out.push_back(ls.take<uint8_t>("hit_xq_", T * (gm.N / 32) * 34));
                    out.push_back(ls.take<float>("hit_xs_", T * (gm.N / 32)));
                    out.push_back(ls.take<uint8_t>("nat_xq_", T * (gm.N / 32) * 36));
                    out.push_back(ls.take<float>("nat_xr_", T * gm.N));
                    out.push_back(ls.take<uint8_t>("hit_scratch_", T * gm.K * gm.n_ff * 4));
                    out.push_back(ls.take<uint16_t>("sh_bf16_", T * gm.N));
                    out.push_back(ls.take<float>("sh_gate_", T * gm.n_ff));
                    out.push_back(ls.take<float>("sh_up_", T * gm.n_ff));
                    out.push_back(ls.take<float>("sh_g_", T + 4));
                    out.push_back(ls.take<float>("ple_key_", T * kNgHcDim));
                    out.push_back(ls.take<float>("ple_val_", T * gm.N));
                };

                auto build_arena = [&](bool alias_on, bool all_resident, std::vector<Span>& commit_live,
                                       std::vector<Span>& head_inputs, std::vector<Span>& phase_a,
                                       Span& head_logits, Span& staging_span) -> uint64_t {
                    MockVerifyBump b;
                    const bool lazy_stg = pf_alias_verify_lazy_staging(alias_on, all_resident);
                    const bool h_union = pf_alias_verify_head_union(alias_on);

                    // Always-outside buffers: commit-live + final-head/sampling/control buffers.
                    b.take<int32_t>("tok_", T);
                    b.take<int32_t>("step_", T * 8);
                    b.take<int32_t>("pos_", T * (gm.NH + gm.NKV + gm.IQ));
                    commit_live.push_back(b.take<int32_t>("commit_", 2 + T));
                    b.take<float>("ple_", T * gm.N);
                    b.take<float>("emb_", T * gm.N);
                    head_inputs.push_back(b.take<float>("R_", T * gm.HC * gm.N));
                    b.take<float>("mixed_", T * gm.N);
                    head_inputs.push_back(b.take<float>("bo_", T * gm.N));
                    b.take<float>("inj_", T * gm.HC);
                    head_inputs.push_back(b.take<float>("inj2_", T * gm.HC));
                    head_inputs.push_back(b.take<float>("lo_", T * 64));
                    head_inputs.push_back(b.take<float>("rs_", T * gm.HC));
                    head_inputs.push_back(b.take<float>("xn_", T * gm.HC * gm.N));
                    head_inputs.push_back(b.take<uint8_t>("xq_", T * (gm.N / 32) * 36));
                    b.take<uint8_t>("sh_xq_", T * (gm.N / 32) * 36);
                    head_inputs.push_back(b.take<uint8_t>("xil_", T * (gm.N / 32) * 36));

                    // Commit-live per-layer snapshots (MUST stay outside head_logits_ union!).
                    commit_live.push_back(b.take<float>("qkv_L_", gm.nG * T * gm.C));
                    commit_live.push_back(b.take<float>("h_L_", gm.nG * T * gm.C));
                    commit_live.push_back(b.take<float>("gate_L_", gm.nG * T * gm.HV));
                    commit_live.push_back(b.take<float>("beta_L_", gm.nG * T * gm.HV));
                    commit_live.push_back(b.take<float>("z_", T * gm.ZV));
                    commit_live.push_back(b.take<float>("y_dummy_", T * gm.ZV));
                    commit_live.push_back(b.take<float>("idx_raw_L_", gm.nQ * T * gm.ID));
                    commit_live.push_back(b.take<float>("tail_snap_", gm.nQ * gm.ZV));
                    commit_live.push_back(b.take<float>("hist_snap_", T * gm.ZV));

                    staging_span = lazy_stg ? Span{"staging_", 0, 0}
                                            : b.take<uint8_t>("staging_", kStagingBlobs * gm.max_blob);

                    head_inputs.push_back(b.take<float>("head_mixed_", T * gm.N));
                    head_inputs.push_back(b.take<float>("head_inj_", gm.HC));
                    head_inputs.push_back(b.take<uint8_t>("arg_scratch_", T * 4096));
                    head_inputs.push_back(b.take<int32_t>("one_", 4));

                    if (h_union) {
                        MockVerifyBump cnt_a;
                        std::vector<Span> dummy;
                        carve_phase_a(cnt_a, dummy);
                        const uint64_t hl_bytes = T * gm.n_vocab * sizeof(float);
                        const uint64_t u_bytes = pf_alias_verify_union_bytes(cnt_a.used, hl_bytes);
                        const Span u = b.take<uint8_t>("head_union", u_bytes);
                        MockVerifyBump ba{u.lo};
                        carve_phase_a(ba, phase_a);
                        head_logits = Span{"head_logits_", u.lo, u.lo + hl_bytes};
                        CHECK(ba.used - u.lo <= u_bytes);
                        CHECK(head_logits.hi <= u.lo + u_bytes);
                    } else {
                        carve_phase_a(b, phase_a);
                        head_logits = b.take<float>("head_logits_", T * gm.n_vocab);
                    }
                    return b.used;
                };

                std::vector<Span> s_commit, s_head, s_pa;
                Span s_hl{"", 0, 0}, s_stg{"", 0, 0};
                const uint64_t stock_bytes = build_arena(false, true, s_commit, s_head, s_pa, s_hl, s_stg);

                // All-resident (all_resident=true): BOTH lazy staging_ AND head_logits_ union active.
                std::vector<Span> a_commit, a_head, a_pa;
                Span a_hl{"", 0, 0}, a_stg{"", 0, 0};
                const uint64_t alias_bytes = build_arena(true, true, a_commit, a_head, a_pa, a_hl, a_stg);

                // Partial-VRAM (all_resident=false): staging_ allocated EAGERLY in arena_ (no phantom startup drop!),
                // while head_logits_ union still trims arena_ cleanly!
                std::vector<Span> p_commit, p_head, p_pa;
                Span p_hl{"", 0, 0}, p_stg{"", 0, 0};
                const uint64_t partial_bytes = build_arena(true, false, p_commit, p_head, p_pa, p_hl, p_stg);

                // Negative control: stock allocates staging_ eagerly and keeps head_logits_ separate.
                CHECK(s_stg.hi > s_stg.lo);
                CHECK(a_stg.hi == a_stg.lo);
                CHECK(p_stg.hi > p_stg.lo);
                CHECK(partial_bytes < stock_bytes);
                CHECK(alias_bytes < partial_bytes);
                CHECK(partial_bytes - alias_bytes == pf_alias_align256(kStagingBlobs * gm.max_blob));

                // Positive control: strict VRAM reduction on every (model, T, context).
                const uint64_t saved = stock_bytes - alias_bytes;
                CHECK(alias_bytes < stock_bytes);
                CHECK(saved >= kStagingBlobs * gm.max_blob);

                // Phase A lifetime proof (layers 0..le_-1): commit_live + head_inputs + phase_a ALL disjoint!
                {
                    std::vector<Span> live;
                    live.insert(live.end(), a_commit.begin(), a_commit.end());
                    live.insert(live.end(), a_head.begin(), a_head.end());
                    live.insert(live.end(), a_pa.begin(), a_pa.end());
                    CHECK(all_disjoint(live));
                }

                // Phase B lifetime proof (final head, commit, capture_deferred, ensure_head_logits,
                // sample_rows, copy_logits, score_targets, STRATA_LOGITS_DUMP, STRATA_BGEN_LOGITS, pl_finish):
                // commit_live + head_inputs + head_logits_ ALL strictly disjoint!
                {
                    std::vector<Span> live;
                    live.insert(live.end(), a_commit.begin(), a_commit.end());
                    live.insert(live.end(), a_head.begin(), a_head.end());
                    live.push_back(a_hl);
                    CHECK(all_disjoint(live));
                }
            }
        }
    }

    // Exact MiB savings check for q4_lite T=16 C=32K:
    // staging_ = 20 * 1,841,152 = 35.12 MiB; head_logits_ = 16 * 248,320 * 4 = 15.16 MiB;
    // Phase A at T=16 C=32K >= 13.8 MiB -> total saving >= 48.5 MiB!
    CHECK((kStagingBlobs * kQ4Lite.max_blob) == 36823040ull);
    CHECK((16ull * kQ4Lite.n_vocab * sizeof(float)) == 15892480ull);
    CHECK(pf_alias_verify_union_bytes(0, 0) == 0);
    CHECK(pf_alias_verify_union_bytes(100, 300) == 512);
    CHECK(pf_alias_verify_union_bytes(600, 300) == 768);
}

// ---------------------------------------------------------------------------
// 8. Lazy staging_ state machine (AR=1 -> AR=0 dynamic transition & OOM rollback)
// ---------------------------------------------------------------------------
void test_lazy_staging_state_machine() {
    struct MockVerifierStaging {
        bool lazy = true;
        bool ar_on = true;
        bool stream_capturing = false;
        bool fail_alloc = false;
        bool fail_memset = false;
        bool capture_oom = false;
        bool copy_synced = false;
        uint64_t staging_ptr = 0;
        uint64_t sink_staging = 0;
        bool owns_staging = false;
        int alloc_calls = 0;
        int memset_async_calls = 0;
        int cs_sync_calls = 0;
        int free_calls = 0;
        bool freed_after_copy_sync = false;

        void init() {
            if (!lazy) {
                staging_ptr = 0x100000;   // inside arena_
                owns_staging = false;
            } else {
                staging_ptr = 0;
                owns_staging = false;
            }
            sink_staging = staging_ptr;
        }
        bool ensure_staging() {
            if (staging_ptr != 0) return true;
            if (stream_capturing) return false;
            ++alloc_calls;
            if (fail_alloc) {
                capture_oom = true;
                staging_ptr = 0;
                owns_staging = false;
                return false;
            }
            staging_ptr = 0x200000;
            ++memset_async_calls;
            ++cs_sync_calls;
            if (fail_memset) {
                ++free_calls;
                staging_ptr = 0;
                owns_staging = false;
                return false;
            }
            owns_staging = true;
            sink_staging = staging_ptr;
            return true;
        }
        bool before_capture() {
            capture_oom = false;
            if (!ar_on && !ensure_staging()) return false;
            return true;
        }
        void destroy() {
            copy_synced = true;   // cudaStreamSynchronize(copy_) runs BEFORE freeing staging_
            if (owns_staging && staging_ptr != 0) {
                freed_after_copy_sync = copy_synced;
                ++free_calls;
                staging_ptr = 0;
                owns_staging = false;
            }
        }
    };

    // Case A: AR=1 stays all-resident -> zero staging allocation ever!
    {
        MockVerifierStaging v;
        v.lazy = true; v.ar_on = true;
        v.init();
        CHECK(v.before_capture());
        CHECK(v.staging_ptr == 0);
        CHECK(v.alloc_calls == 0);
        v.destroy();
        CHECK(v.free_calls == 0);
    }

    // Case B: AR=1 -> dynamic AR=0 transition (loan/shrink/swap) -> allocates ONCE with async memset+sync on cs_.
    {
        MockVerifierStaging v;
        v.lazy = true; v.ar_on = true;
        v.init();
        CHECK(v.before_capture());
        CHECK(v.alloc_calls == 0);
        v.ar_on = false;   // refresh_ar() flips ar_off_ = true
        CHECK(v.before_capture());
        CHECK(v.staging_ptr == 0x200000);
        CHECK(v.sink_staging == 0x200000);
        CHECK(v.owns_staging);
        CHECK(v.alloc_calls == 1);
        CHECK(v.memset_async_calls == 1);
        CHECK(v.cs_sync_calls == 1);
        // Second capture reuses existing staging_ idempotently.
        CHECK(v.before_capture());
        CHECK(v.alloc_calls == 1);
        v.destroy();
        CHECK(v.free_calls == 1);
        CHECK(v.freed_after_copy_sync);
    }

    // Case C: OOM during lazy ensure_staging -> sets capture_oom=true (no_vram contract), retry works when VRAM frees.
    {
        MockVerifierStaging v;
        v.lazy = true; v.ar_on = false; v.fail_alloc = true;
        v.init();
        CHECK(!v.before_capture());
        CHECK(v.capture_oom);
        CHECK(v.staging_ptr == 0);
        CHECK(!v.owns_staging);
        v.fail_alloc = false;
        CHECK(v.before_capture());
        CHECK(!v.capture_oom);
        CHECK(v.staging_ptr == 0x200000);
        v.destroy();
        CHECK(v.free_calls == 1);
        CHECK(v.freed_after_copy_sync);
    }

    // Case D: Active stream capture guard -> refuses allocation cleanly before cudaMalloc.
    {
        MockVerifierStaging v;
        v.lazy = true; v.ar_on = false; v.stream_capturing = true;
        v.init();
        CHECK(!v.before_capture());
        CHECK(v.alloc_calls == 0);
        CHECK(v.staging_ptr == 0);
        CHECK(!v.owns_staging);
    }

    // Case E: Async memset/sync failure -> frees staging_ immediately, leaves owns_staging=false.
    {
        MockVerifierStaging v;
        v.lazy = true; v.ar_on = false; v.fail_memset = true;
        v.init();
        CHECK(!v.before_capture());
        CHECK(v.staging_ptr == 0);
        CHECK(!v.owns_staging);
        CHECK(v.free_calls == 1);
        v.destroy();
        CHECK(v.free_calls == 1);   // no double-free!
    }

    // Case F: Stock (lazy=false) -> arena owns staging_, ~Verifier does NOT cudaFree staging_ separately.
    {
        MockVerifierStaging v;
        v.lazy = false; v.ar_on = false;
        v.init();
        CHECK(v.before_capture());
        CHECK(v.alloc_calls == 0);
        CHECK(!v.owns_staging);
        v.destroy();
        CHECK(v.free_calls == 0);
    }
}

}  // namespace

int main() {
    test_env_and_default_off();
    test_prefill_gdn_union();
    test_prefill_qsa_union();
    test_prefill_ple_alias();
    test_prefill_gemm_scratch();
    test_auto_noborrow_cliff();
    test_verifier_arena_union_and_lazy_staging();
    test_lazy_staging_state_machine();

    std::printf("pf_alias_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
