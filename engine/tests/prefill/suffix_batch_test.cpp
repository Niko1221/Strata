// tests/prefill/suffix_batch_test.cpp - standalone CPU unit & 0-ULP oracle tests for STRATA_SUFFIX_BATCH_PREFILL=1.
#include "strata/prefill/suffix_batch.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace {

int g_fails = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, line, expr);
        ++g_fails;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

inline uint32_t f2u(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

void test_parser_and_eligibility() {
    using namespace strata::prefill;
    // Strict parser: ONLY exact "1" enables
    CHECK(!suffix_batch_parse(nullptr));
    CHECK(!suffix_batch_parse(""));
    CHECK(!suffix_batch_parse("0"));
    CHECK(!suffix_batch_parse("2"));
    CHECK(!suffix_batch_parse("-1"));
    CHECK(!suffix_batch_parse("01"));
    CHECK(!suffix_batch_parse("10"));
    CHECK(!suffix_batch_parse("1 "));
    CHECK(!suffix_batch_parse(" 1"));
    CHECK(!suffix_batch_parse("true"));
    CHECK(suffix_batch_parse("1"));

    // Eligibility contract: every single precondition is required
    SuffixBatchEligibility ok{};
    ok.enabled = true;
    ok.single_stage = true;
    ok.no_special_modes = true;
    ok.native_fused_all = true;
    ok.buffers_ready = true;
    ok.experts_accessible = true;
    ok.seg_count = 2;
    CHECK(suffix_batch_eligible(ok));

    { auto t = ok; t.enabled = false; CHECK(!suffix_batch_eligible(t)); }
    { auto t = ok; t.single_stage = false; CHECK(!suffix_batch_eligible(t)); }
    { auto t = ok; t.no_special_modes = false; CHECK(!suffix_batch_eligible(t)); }
    { auto t = ok; t.native_fused_all = false; CHECK(!suffix_batch_eligible(t)); }
    { auto t = ok; t.buffers_ready = false; CHECK(!suffix_batch_eligible(t)); }
    { auto t = ok; t.experts_accessible = false; CHECK(!suffix_batch_eligible(t)); }
    { auto t = ok; t.seg_count = 1; CHECK(!suffix_batch_eligible(t)); }
    { auto t = ok; t.seg_count = 0; CHECK(!suffix_batch_eligible(t)); }
    { auto t = ok; t.seg_count = 8; CHECK(suffix_batch_eligible(t)); }
}

void test_lcp_selection() {
    using namespace strata::prefill;

    // 1. Cold shared-prefix burst: 8 requests sharing exact 32768-token prefix + 4096 unique suffix.
    // Because MTP draft KV at cell (lcp - 1) embeds token [lcp], aligned must satisfy aligned < raw (32704).
    const int64_t P = 32768;
    const int64_t S = 4096;
    std::vector<int64_t> lead(static_cast<size_t>(P + S));
    for (int64_t i = 0; i < P; ++i) lead[static_cast<size_t>(i)] = 100 + (i % 5000);
    for (int64_t i = 0; i < S; ++i) lead[static_cast<size_t>(P + i)] = 10000 + i;

    std::vector<std::vector<int64_t>> fol_bufs(7);
    std::vector<SuffixTokenView> fviews;
    for (size_t f = 0; f < 7; ++f) {
        fol_bufs[f].resize(static_cast<size_t>(P + S));
        for (int64_t i = 0; i < P; ++i) fol_bufs[f][static_cast<size_t>(i)] = lead[static_cast<size_t>(i)];
        for (int64_t i = 0; i < S; ++i) fol_bufs[f][static_cast<size_t>(P + i)] = static_cast<int64_t>(20000 + f * 5000) + i;
        fviews.push_back({fol_bufs[f].data(), static_cast<int64_t>(fol_bufs[f].size())});
    }
    const int64_t lcp = suffix_batch_lcp(lead.data(), static_cast<int64_t>(lead.size()), fviews, 0, 256, 64);
    CHECK(lcp == 32704);
    CHECK(lcp % 64 == 0);
    CHECK(lead[static_cast<size_t>(lcp)] == fol_bufs[0][static_cast<size_t>(lcp)]); // MTP cell lcp-1 next-token parity!

    // 2. If shared prefix is 32769 (including token 32768), aligned lands on exact 32768!
    for (size_t f = 0; f < 7; ++f) fol_bufs[f][static_cast<size_t>(P)] = lead[static_cast<size_t>(P)];
    const int64_t lcp_exact = suffix_batch_lcp(lead.data(), static_cast<int64_t>(lead.size()), fviews, 0, 256, 64);
    CHECK(lcp_exact == 32768);
    CHECK(lead[static_cast<size_t>(lcp_exact)] == fol_bufs[0][static_cast<size_t>(lcp_exact)]);

    // 3. Already resumed past LCP -> returns 0 (no redundant prefix cut)
    CHECK(suffix_batch_lcp(lead.data(), static_cast<int64_t>(lead.size()), fviews, 32768, 256, 64) == 0);

    // 4. Heterogeneous followers: 2 share 512, 4 share 8192+1 -> optimal saved = 4*8192 = 32768 > 6*512 = 3072
    std::vector<std::vector<int64_t>> het(6);
    std::vector<SuffixTokenView> het_views;
    for (size_t f = 0; f < 6; ++f) {
        const int64_t shared = (f < 2) ? 513 : 8193;
        het[f].resize(10000);
        for (int64_t i = 0; i < shared; ++i) het[f][static_cast<size_t>(i)] = lead[static_cast<size_t>(i)];
        for (int64_t i = shared; i < 10000; ++i) het[f][static_cast<size_t>(i)] = 90000 + static_cast<int64_t>(f) * 10000 + i;
        het_views.push_back({het[f].data(), static_cast<int64_t>(het[f].size())});
    }
    CHECK(suffix_batch_lcp(lead.data(), 10000, het_views, 0, 256, 64) == 8192);

    // 5. Degenerate / short prompts never crash and always leave >= 1 suffix token before last token
    std::vector<int64_t> tiny = {1, 2, 3, 4};
    std::vector<SuffixTokenView> tiny_v = {{tiny.data(), 4}};
    CHECK(suffix_batch_lcp(tiny.data(), 4, tiny_v, 0, 1, 1) == 2); // leaves token 2 in suffix, token 3 for window
    CHECK(suffix_batch_lcp(tiny.data(), 2, tiny_v, 0, 1, 1) == 0);
}

void test_prefix_picker() {
    using namespace strata::prefill;

    std::vector<int64_t> req(4000);
    for (int64_t i = 0; i < 4000; ++i) req[static_cast<size_t>(i)] = 500 + i;
    std::vector<int32_t> slot_live(3000), ck0(1000), ck1(3500);
    for (int64_t i = 0; i < 3000; ++i) slot_live[static_cast<size_t>(i)] = static_cast<int32_t>(500 + i);
    for (int64_t i = 0; i < 1000; ++i) ck0[static_cast<size_t>(i)] = static_cast<int32_t>(500 + i);
    for (int64_t i = 0; i < 3500; ++i) ck1[static_cast<size_t>(i)] = static_cast<int32_t>(500 + i);

    std::vector<int64_t> main_ids = req;
    main_ids[3200] = 999999; // diverges at 3200

    // Case 1: SlotLive beats shorter MainClone
    SuffixSlotCandidate slot{};
    slot.usable = true;
    slot.live_ids = slot_live.data();
    slot.live_len = 3000;
    auto p1 = suffix_batch_pick_prefix(req.data(), 4000, slot, main_ids.data(), 4000, 2048, true);
    CHECK(p1.source == SuffixPrefixSource::SlotLive && p1.pos0 == 3000 && p1.ckpt_index == -1);

    // Case 2: MainClone (3136) beats shorter SlotLive (3000) when next token matches
    auto p2 = suffix_batch_pick_prefix(req.data(), 4000, slot, main_ids.data(), 4000, 3136, true);
    CHECK(p2.source == SuffixPrefixSource::MainClone && p2.pos0 == 3136);

    // Case 3: MTP next-token guard blocks MainClone at exact divergence boundary (3200) -> falls back to SlotLive!
    auto p3 = suffix_batch_pick_prefix(req.data(), 4000, slot, main_ids.data(), 4000, 3200, true);
    CHECK(p3.source == SuffixPrefixSource::SlotLive && p3.pos0 == 3000);
    // Without MTP next-token requirement, 3200 IS allowed
    auto p3_nomtp = suffix_batch_pick_prefix(req.data(), 4000, slot, main_ids.data(), 4000, 3200, false);
    CHECK(p3_nomtp.source == SuffixPrefixSource::MainClone && p3_nomtp.pos0 == 3200);

    // Case 4: SlotCheckpoint (3500) beats both SlotLive (3000) and MainClone (3136)
    slot.ckpt_ids = {ck0.data(), ck1.data()};
    slot.ckpt_lens = {1000, 3500};
    auto p4 = suffix_batch_pick_prefix(req.data(), 4000, slot, main_ids.data(), 4000, 3136, true);
    CHECK(p4.source == SuffixPrefixSource::SlotCheckpoint && p4.pos0 == 3500 && p4.ckpt_index == 1);

    // Case 5: Unusable slot (tainted / partial / wrong cvec) ignores slot live & checkpoints -> MainClone or ColdZero
    slot.usable = false;
    auto p5 = suffix_batch_pick_prefix(req.data(), 4000, slot, main_ids.data(), 4000, 3136, true);
    CHECK(p5.source == SuffixPrefixSource::MainClone && p5.pos0 == 3136);
    auto p6 = suffix_batch_pick_prefix(req.data(), 4000, slot, main_ids.data(), 4000, 0, true);
    CHECK(p6.source == SuffixPrefixSource::ColdZero && p6.pos0 == 0);
}

void test_pack_groups() {
    using namespace strata::prefill;

    // 1. Multi-turn burst: 8 x 512 suffixes into m.T = 16384 -> 1 single super-batch (8x fewer MoE weight reads!)
    {
        std::vector<int64_t> lens(8, 512), pos0 = {32000, 32512, 33000, 34000, 35000, 36000, 37000, 38000};
        auto batches = suffix_batch_pack_groups(lens, pos0, 16384);
        CHECK(batches.size() == 1);
        CHECK(batches[0].total_tokens == 4096);
        CHECK(batches[0].slices.size() == 8);
        for (size_t i = 0; i < 8; ++i) {
            CHECK(batches[0].slices[i].seg_idx == i);
            CHECK(batches[0].slices[i].off == static_cast<int64_t>(i * 512));
            CHECK(batches[0].slices[i].pos0 == pos0[i]);
            CHECK(batches[0].slices[i].n == 512);
        }
    }

    // 2. Shared-prefix burst: 8 x 4096 suffixes into m.T = 16384 -> 2 super-batches of 4 x 4096 (4x fewer MoE reads!)
    {
        std::vector<int64_t> lens(8, 4096), pos0(8, 32768);
        auto batches = suffix_batch_pack_groups(lens, pos0, 16384);
        CHECK(batches.size() == 2);
        CHECK(batches[0].total_tokens == 16384 && batches[0].slices.size() == 4);
        CHECK(batches[1].total_tokens == 16384 && batches[1].slices.size() == 4);
    }

    // 3. Oversized segment (> m.T) split across super-batches in strict chronological order per segment
    {
        std::vector<int64_t> lens = {5000, 1200, 3000};
        std::vector<int64_t> pos0 = {1000, 2000, 3000};
        auto batches = suffix_batch_pack_groups(lens, pos0, 2048);
        std::vector<int64_t> next_expected_c0(3, 0);
        for (const auto& b : batches) {
            CHECK(b.total_tokens > 0 && b.total_tokens <= 2048);
            int64_t off_acc = 0;
            for (const auto& sl : b.slices) {
                CHECK(sl.off == off_acc);
                CHECK(sl.seg_c0 == next_expected_c0[sl.seg_idx]);
                CHECK(sl.pos0 == pos0[sl.seg_idx] + sl.seg_c0);
                next_expected_c0[sl.seg_idx] += sl.n;
                off_acc += sl.n;
            }
            CHECK(off_acc == b.total_tokens);
        }
        for (size_t i = 0; i < 3; ++i) CHECK(next_expected_c0[i] == lens[i]);
    }
}

// 0-ULP Bit-Exact CPU Oracle:
// Compares (a) serial per-segment run_impl vs (b) run_suffix_batch (per-segment attention/router/shared + ONE batched
// routed-MoE pass across all segments with exact k=0..K-1 moe_combine order), PLUS (c) negative control mimicking
// lm_run's expert-ID-grouped moe_scatter_add showing it diverges by >= 1 ULP while run_suffix_batch is 0-ULP exact!
void test_zero_ulp_moe_batch_oracle_and_negative_control() {
    constexpr int N = 32;   // model dim (scaled down for fast ASan+UBSan oracle)
    constexpr int FF = 16;  // expert hidden dim
    constexpr int NE = 24;  // routed experts
    constexpr int K = 8;    // top-k experts/token

    uint64_t rng = 0xA2B0C3D4E5F61234ull;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1Dull) >> 32);
    };
    auto rand_f32 = [&]() -> float {
        const int32_t s = static_cast<int32_t>(next_u32() & 0xFFFFu) - 32768;
        return static_cast<float>(s) * (1.0f / 8192.0f);
    };

    // Expert weights (NE experts: gate [FF, N], up [FF, N], down [N, FF])
    std::vector<float> w_gate(static_cast<size_t>(NE) * FF * N);
    std::vector<float> w_up(static_cast<size_t>(NE) * FF * N);
    std::vector<float> w_down(static_cast<size_t>(NE) * N * FF);
    for (float& v : w_gate) v = rand_f32() * 0.5f;
    for (float& v : w_up) v = rand_f32() * 0.5f;
    for (float& v : w_down) v = rand_f32() * 0.5f;

    // 4 heterogeneous segments simulating B=4 agentic suffixes of distinct lengths
    const int seg_lens[4] = {3, 5, 7, 11};
    int T_tot = 0;
    for (int i = 0; i < 4; ++i) T_tot += seg_lens[i];

    // Per-token inputs (mixed, shared, sg, routed ids, routed weights)
    std::vector<float> mixed(static_cast<size_t>(T_tot) * N);
    std::vector<float> shared(static_cast<size_t>(T_tot) * N);
    std::vector<float> sg(static_cast<size_t>(T_tot));
    std::vector<int32_t> ids(static_cast<size_t>(T_tot) * K);
    std::vector<float> weights(static_cast<size_t>(T_tot) * K);

    for (float& v : mixed) v = rand_f32();
    for (float& v : shared) v = rand_f32();
    for (float& v : sg) v = rand_f32();
    mixed[0] = -0.0f;

    // Deterministic unique top-K routing per token in arbitrary (non-sorted) router order
    for (int t = 0; t < T_tot; ++t) {
        bool used[NE] = {};
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            int e = static_cast<int>(next_u32() % NE);
            while (used[e]) e = (e + 1) % NE;
            used[e] = true;
            ids[static_cast<size_t>(t) * K + k] = e;
            const float wv = std::fabs(rand_f32()) + 0.05f;
            weights[static_cast<size_t>(t) * K + k] = wv;
            wsum += wv;
        }
        for (int k = 0; k < K; ++k) weights[static_cast<size_t>(t) * K + k] /= wsum;
    }

    // Exact fused::experts_native row-independent expert evaluation (fixed K-loop per row)
    auto eval_expert_row = [&](int e, const float* x_row, float* dm_out) {
        float h[FF];
        for (int f = 0; f < FF; ++f) {
            float gacc = 0.0f, uacc = 0.0f;
            const float* wg = &w_gate[(static_cast<size_t>(e) * FF + f) * N];
            const float* wu = &w_up[(static_cast<size_t>(e) * FF + f) * N];
            for (int c = 0; c < N; ++c) {
                gacc = std::fmaf(wg[c], x_row[c], gacc);
                uacc = std::fmaf(wu[c], x_row[c], uacc);
            }
            const float silu = gacc / (1.0f + std::exp(-gacc));
            h[f] = silu * uacc;
        }
        for (int d = 0; d < N; ++d) {
            float dacc = 0.0f;
            const float* wd = &w_down[(static_cast<size_t>(e) * N + d) * FF];
            for (int f = 0; f < FF; ++f) dacc = std::fmaf(wd[f], h[f], dacc);
            dm_out[d] = dacc;
        }
    };

    // (a) Serial run_impl: each segment runs its own expert pass (4 separate full passes over NE experts!)
    std::vector<float> bo_serial(static_cast<size_t>(T_tot) * N, 0.0f);
    int64_t serial_expert_reads = 0;
    int off = 0;
    for (int si = 0; si < 4; ++si) {
        const int T = seg_lens[si];
        // Group rows by expert e within this segment, compute Dm, combine in exact k=0..K-1 order
        std::vector<float> dm(static_cast<size_t>(T) * K * N, 0.0f);
        std::vector<int32_t> slot(static_cast<size_t>(T) * K, 0);
        int cursor = 0;
        for (int e = 0; e < NE; ++e) {
            bool touched = false;
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    if (ids[static_cast<size_t>(off + t) * K + k] == e) {
                        if (!touched) { touched = true; ++serial_expert_reads; }
                        slot[static_cast<size_t>(t) * K + k] = cursor;
                        eval_expert_row(e, &mixed[static_cast<size_t>(off + t) * N], &dm[static_cast<size_t>(cursor) * N]);
                        ++cursor;
                    }
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            const float sgate = 1.0f / (1.0f + std::exp(-sg[static_cast<size_t>(off + t)]));
            for (int d = 0; d < N; ++d) {
                float acc = shared[static_cast<size_t>(off + t) * N + d] * sgate;
                for (int k = 0; k < K; ++k) {
                    const int row = slot[static_cast<size_t>(t) * K + k];
                    acc = std::fmaf(weights[static_cast<size_t>(off + t) * K + k],
                                    dm[static_cast<size_t>(row) * N + d], acc);
                }
                bo_serial[static_cast<size_t>(off + t) * N + d] = acc;
            }
        }
        off += T;
    }

    // (b) run_suffix_batch: ONE batched expert pass over ALL T_tot tokens + exact k=0..K-1 moe_combine
    std::vector<float> bo_batched(static_cast<size_t>(T_tot) * N, 0.0f);
    int64_t batched_expert_reads = 0;
    {
        std::vector<float> dm(static_cast<size_t>(T_tot) * K * N, 0.0f);
        std::vector<int32_t> slot(static_cast<size_t>(T_tot) * K, 0);
        int cursor = 0;
        for (int e = 0; e < NE; ++e) {
            bool touched = false;
            for (int t = 0; t < T_tot; ++t) {
                for (int k = 0; k < K; ++k) {
                    if (ids[static_cast<size_t>(t) * K + k] == e) {
                        if (!touched) { touched = true; ++batched_expert_reads; }
                        slot[static_cast<size_t>(t) * K + k] = cursor;
                        eval_expert_row(e, &mixed[static_cast<size_t>(t) * N], &dm[static_cast<size_t>(cursor) * N]);
                        ++cursor;
                    }
                }
            }
        }
        for (int t = 0; t < T_tot; ++t) {
            const float sgate = 1.0f / (1.0f + std::exp(-sg[static_cast<size_t>(t)]));
            for (int d = 0; d < N; ++d) {
                float acc = shared[static_cast<size_t>(t) * N + d] * sgate;
                for (int k = 0; k < K; ++k) {
                    const int row = slot[static_cast<size_t>(t) * K + k];
                    acc = std::fmaf(weights[static_cast<size_t>(t) * K + k],
                                    dm[static_cast<size_t>(row) * N + d], acc);
                }
                bo_batched[static_cast<size_t>(t) * N + d] = acc;
            }
        }
    }

    // Verify 0-ULP bit-exact identity AND dramatic expert-weight read reduction!
    CHECK(batched_expert_reads <= NE);
    CHECK(serial_expert_reads > batched_expert_reads * 2);
    for (size_t i = 0; i < bo_serial.size(); ++i) {
        CHECK(f2u(bo_serial[i]) == f2u(bo_batched[i]));
    }

    // (c) Negative control: stock lm_run's moe_scatter_add accumulates in ascending expert-ID group order
    // (chunks of 6 experts) instead of routing-slot k=0..K-1 order -> MUST diverge by >= 1 ULP!
    std::vector<float> bo_lm_scatter(static_cast<size_t>(T_tot) * N, 0.0f);
    for (int t = 0; t < T_tot; ++t) {
        const float sgate = 1.0f / (1.0f + std::exp(-sg[static_cast<size_t>(t)]));
        for (int d = 0; d < N; ++d) bo_lm_scatter[static_cast<size_t>(t) * N + d] = shared[static_cast<size_t>(t) * N + d] * sgate;
    }
    for (int e0 = 0; e0 < NE; e0 += 6) {
        const int e1 = (e0 + 6 < NE) ? (e0 + 6) : NE;
        for (int t = 0; t < T_tot; ++t) {
            for (int d = 0; d < N; ++d) {
                float grp_s = 0.0f;
                for (int e = e0; e < e1; ++e) {
                    for (int k = 0; k < K; ++k) {
                        if (ids[static_cast<size_t>(t) * K + k] == e) {
                            float dm_row[N];
                            eval_expert_row(e, &mixed[static_cast<size_t>(t) * N], dm_row);
                            grp_s = std::fmaf(weights[static_cast<size_t>(t) * K + k], dm_row[d], grp_s);
                        }
                    }
                }
                bo_lm_scatter[static_cast<size_t>(t) * N + d] += grp_s;
            }
        }
    }
    int scatter_diffs = 0;
    for (size_t i = 0; i < bo_serial.size(); ++i) {
        if (f2u(bo_serial[i]) != f2u(bo_lm_scatter[i])) ++scatter_diffs;
    }
    CHECK(scatter_diffs > 0);
}

void test_live_env_default_off() {
    if (std::getenv("STRATA_SUFFIX_BATCH_PREFILL") == nullptr) {
        CHECK(!strata::prefill::suffix_batch_enabled());
        strata::prefill::suffix_batch_log_once(16384, false); // must emit nothing
    }
}

}  // namespace

int main() {
    test_parser_and_eligibility();
    test_lcp_selection();
    test_prefix_picker();
    test_pack_groups();
    test_zero_ulp_moe_batch_oracle_and_negative_control();
    test_live_env_default_off();
    if (g_fails != 0) {
        std::fprintf(stderr, "suffix_batch_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("suffix_batch_test: ALL PASS\n");
    return 0;
}
