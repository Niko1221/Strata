// mtp_draft_head_row_cap (include/strata/core/mtp_head_rule.hpp): the draft head subset's row bytes (#5841).  No GPU.
#include <cstdio>

#include "strata/core/mtp_head_rule.hpp"

using strata::core::mtp_draft_head_row_cap;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    using strata::core::mtp_pending_logits_bytes;
    // A main drafter at two rows and two four-row slots, including shared heads.
    const auto solo = mtp_pending_logits_bytes(2, 248320, false);
    const auto slot = mtp_pending_logits_bytes(4, 248320, false);
    CHECK(solo == 1986560 && slot == 3973120);
    CHECK(solo + 2 * slot == 9932800);
    CHECK(mtp_pending_logits_bytes(4, 248320, true) == 0);
    const int64_t n = 2560;
    const int64_t iq4_xs = n / 256 * 136;   // 1360
    const int64_t q4_0 = n / 32 * 18;       // 1440
    const int64_t q6_k = n / 256 * 210;     // 2100
    const int64_t q8_0 = n / 32 * 34;       // 2720
    CHECK(iq4_xs == 1360 && q4_0 == 1440);
    // #5841: an IQ4_XS head rewritten as Q4_0 needs the Q4_0 row: 106,299 rows x 80 bytes = 8.1 MiB more than the head's own
    CHECK(mtp_draft_head_row_cap(iq4_xs, n, true) == q4_0);
    CHECK(106299 * (mtp_draft_head_row_cap(iq4_xs, n, true) - iq4_xs) == 106299 * 80);
    // --mtp-q4 off: the head's own row, as before
    CHECK(mtp_draft_head_row_cap(iq4_xs, n, false) == iq4_xs);
    // formats at least as wide as Q4_0: unchanged
    CHECK(mtp_draft_head_row_cap(q6_k, n, true) == q6_k);
    CHECK(mtp_draft_head_row_cap(q8_0, n, true) == q8_0);
    CHECK(mtp_draft_head_row_cap(q4_0, n, true) == q4_0);
    // an n_embd that is no multiple of 32 has no Q4_0 row: the head's own
    CHECK(mtp_draft_head_row_cap(iq4_xs, 2564, true) == iq4_xs);
    // MTP loading, bind and prompt each have their own temporary peak.
    // The native projections stay resident alongside the Q4 copy.
    for (bool proj : {false, true}) for (bool head : {false, true}) {
        constexpr uint64_t mib = 1ull << 20;
        strata::core::MtpPackBytes pack;
        pack.dense = 128*mib;
        pack.experts = 675*mib;
        pack.expert_upload = 64*mib;
        if (proj) {
            pack.add_projection(2560, 2560);
            pack.add_projection(3, 32); // packed bytes round up separately
        }
        pack.set_subset(100000, 1760, 2560, head);
        const uint64_t q4 = proj ? 2560 * 1440 + 256 : 0;
        const uint64_t load = 128*mib + q4 + (proj ? 10240 : 0);
        const uint64_t bind = 800000 + (head ? 320000000 + 10240 : 0);
        CHECK(pack.dense + pack.experts + pack.extra_weights() == 803*mib + q4);
        CHECK(pack.load_peak() == load && pack.bind_peak() == bind);
        CHECK(pack.host_peak(64*mib, 4096) == std::max(load, bind));
        CHECK(pack.host_peak(400*mib, 0) == 400*mib);
        CHECK(pack.host_peak(0, 400*mib) == 400*mib + 400000);
        std::printf("mtp proj=%d head=%d extra=%llu load=%llu bind=%llu peak=%llu\n",
                    (int) proj, (int) head, (unsigned long long) pack.extra_weights(),
                    (unsigned long long) pack.load_peak(), (unsigned long long) pack.bind_peak(),
                    (unsigned long long) pack.host_peak(64*mib, 4096));
        pack.set_subset(0, 1760, 2560, true);
        CHECK(pack.bind_peak() == 0);
    }
    strata::core::MtpPackBytes subset;
    subset.set_subset(100000, 1680, 2048, false);
    CHECK(subset.extra_weights() == 0 && subset.bind_peak() == 800000);
    subset.q6_packed = true;
    subset.set_subset(100000, 1680, 2048, false);
    CHECK(subset.extra_weights() == 168000000 && subset.head_scratch == 336000000);
    CHECK(subset.bind_peak() == 336800000 && subset.host_peak(0, 0) == 336800000);
    std::printf("mtp Q6 subset copy=%llu host=%llu\n", (unsigned long long) subset.subset_copy,
                (unsigned long long) subset.head_scratch);
    subset.set_subset(100000, 1680, 2048, true);
    CHECK(subset.extra_weights() == 0 && subset.head_scratch == 283200000 + 8192);
    subset.set_subset(100000, 1152, 2048, false);
    CHECK(subset.extra_weights() == 0 && subset.head_scratch == 0);
    using strata::core::mtp_q6_packed_bytes;
    CHECK(!mtp_q6_packed_bytes(2047, 2048) && !mtp_q6_packed_bytes(2048, 768));
    CHECK(!mtp_q6_packed_bytes(2048, 2049) && mtp_q6_packed_bytes(2048, 1024) == 2048 * 840);
    CHECK(mtp_q6_packed_bytes(2049, 1280) == 2049 * 1050 + 128 + 192 + 176);
    subset.q8_sm60 = true;
    subset.set_subset(100000, 2176, 2048, false);
    CHECK(subset.extra_weights() == 0 && subset.head_scratch == 435200000);
    subset.set_subset(100000, 8704, 8192, false);
    CHECK(subset.extra_weights() == 870400000 && subset.head_scratch == 0);
    subset.set_subset(0, 1680, 2048, false);
    CHECK(subset.extra_weights() == 0 && subset.bind_peak() == 0);
    strata::core::MtpPackBytes tiny;
    tiny.dense = 32;
    tiny.expert_upload = 64ull << 20;
    CHECK(tiny.load_peak() == 64ull << 20);
    if (failed) { std::fprintf(stderr, "mtp_head_rule_test: %d failed\n", failed); return 1; }
    std::printf("mtp_head_rule_test: ok\n");
    return 0;
}
