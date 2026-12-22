// engine/tests/core/ink_hip_mapped_attn_test.cpp
// Pure-C++ CPU unit test for STRATA_INK_MAPPED_ATTN config parser, multi-slot scheduling,
// hysteresis re-admission boundary, and pigeonhole page-cap invariants (no GPU required).
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors.
#include "ink_hip_mapped_attn_cfg.hpp"

#include <cstdio>
#include <string>

using namespace strata::inkling2::hip::mapped_attn;

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); ++g_fail; } } while (0)

int main() {
    Config c{};
    std::string warn;

    // 1. Default OFF / explicit disable tokens produce no warning and stay disabled.
    for (const char* raw : {static_cast<const char*>(nullptr), "", "   ", "0", "off", "OFF", "false", "No", "  false  "}) {
        c.enabled = true;
        warn = "stale";
        CHECK(!parse_config(raw, c, &warn));
        CHECK(!c.enabled);
        CHECK(warn.empty());
    }

    // 2. Bare enable tokens produce documented Paper Sec. 3.3 defaults.
    for (const char* raw : {"1", "on", "ON", "true", "Yes", "  1  "}) {
        CHECK(parse_config(raw, c, &warn));
        CHECK(c.enabled);
        CHECK(!c.contiguous_pages);
        CHECK(c.n_sink == 64);
        CHECK(c.n_local == 1024);
        CHECK(c.top_pages == 256);
        CHECK(c.min_ctx == 5184);
        CHECK(warn.empty());
    }

    CHECK(parse_config("top=64", c, &warn));
    CHECK(c.top_pages == 64 && c.min_ctx == 4096);

    // 3. Explicit key=value overrides, whitespace tolerance, and min_ctx clamping to min_safe.
    CHECK(parse_config("top=128, local=1024, sink=64, min=6000, mode=contiguous", c, &warn));
    CHECK(c.enabled && c.contiguous_pages && c.top_pages == 128 && c.n_local == 1024 && c.n_sink == 64 && c.min_ctx == 6000);

    CHECK(parse_config("contig,top_pages=32,n_local=1536,n_sink=128,min_ctx=100", c, &warn));
    CHECK(c.enabled && c.contiguous_pages && c.top_pages == 32 && c.n_local == 1536 && c.n_sink == 128);
    // min_safe = 128 + 1536 + 32*16 = 2176
    CHECK(c.min_ctx == 2176);

    CHECK(parse_config("semantic,pages=256,sink=0,local=4096", c, &warn));
    CHECK(c.enabled && !c.contiguous_pages && c.top_pages == 256 && c.n_sink == 0 && c.n_local == 4096);
    // min_safe = 0 + 4096 + 256*16 = 8192
    CHECK(c.min_ctx == 8192);

    // 4. Rejections: disable-token trailing garbage, malformed syntax, overflow, out-of-range, unaligned values.
    const char* bad_inputs[] = {
        "0,top=32",
        "off,bogus=1",
        "1,top=32",
        ",",
        "top=64,",
        ",top=64",
        "top=64,,local=1024",
        "top=",
        "=64",
        "bogus=1",
        "mode=random",
        "top=-16",
        "top=+64",
        "top=0x40",
        "top=9999999999999999999999999",
        "top=15",
        "top=257",
        "local=1020",
        "local=1025",
        "local=4100",
        "sink=62",
        "sink=260",
        "min=2000000",
        "top=64abc",
    };
    for (const char* raw : bad_inputs) {
        c.enabled = true;
        warn.clear();
        CHECK(!parse_config(raw, c, &warn));
        CHECK(!c.enabled);
        CHECK(!warn.empty());
    }

    // 5. Initial admission + 512-token generation hysteresis rule.
    CHECK(parse_config("1", c, &warn));
    CHECK(compute_target_rem_tok(0, 5183, c) == 0);
    // Initial admission at qp=16384: raw=15361 -> aligned=15360 (minimal local window = 1025)
    const int t0 = compute_target_rem_tok(0, 16384, c);
    CHECK(t0 == 15360);
    // For the next 511 generated tokens (qp = 16385 .. 16894), hysteresis keeps boundary fixed at 15360.
    CHECK(compute_target_rem_tok(t0, 16384 + 63, c) == t0);
    CHECK(compute_target_rem_tok(t0, 16384 + 256, c) == t0);
    CHECK(compute_target_rem_tok(t0, 15360 + 1024 + 512 - 2, c) == t0);
    // Once local window reaches n_local + 512 = 1536 (qp + 1 - 15360 == 1536 -> qp = 16895), advance cleanly.
    CHECK(compute_target_rem_tok(t0, 15360 + 1024 + 512 - 1, c) == 15872);
    // Rollback below prev_rem_tok re-aligns downward cleanly.
    CHECK(compute_target_rem_tok(15360, 5184, c) == 4160);

    // 6. Multi-slot segment capacity rounding & split-KV sizing.
    CHECK(compute_seg_cap(0, 1) == 0);
    CHECK(compute_seg_cap(1, 1) == 4);
    CHECK(compute_seg_cap(4, 1) == 4);
    CHECK(compute_seg_cap(5, 1) == 8);
    CHECK(compute_seg_cap(2, 4) == 2); // P=4, 16K: no 2x VRAM over-allocation
    CHECK(compute_seg_cap(3, 4) == 4);
    CHECK(compute_seg_cap(1, 8) == 1); // P>=8: exact segment count
    CHECK(compute_seg_cap(3, 16) == 3);
    CHECK(compute_ksplits(1) == 8);
    CHECK(compute_ksplits(4) == 4);
    CHECK(compute_ksplits(8) == 2);
    CHECK(align_up_256(0) == 0 && align_up_256(1) == 256 && align_up_256(256) == 256 && align_up_256(257) == 512);

    // 7. Pigeonhole eviction-budget invariant: even if every evicted page lost 3 blocks (worst case),
    //    total emitted pages across a full 2048-block segment cannot exceed kMaxPagesPerSeg (768).
    CHECK(kEvictCapBudget == 1024);
    CHECK(!pigeonhole_evict_blocked(kWOpen - 1, kEvictCapBudget));
    CHECK(!pigeonhole_evict_blocked(kWOpen, kEvictCapBudget - 3));
    CHECK(pigeonhole_evict_blocked(kWOpen, kEvictCapBudget - 2));
    {
        int n_open = 0, n_pages = 0, lost_cap = 0;
        int cnt[kWOpen]{};
        for (int b = 0; b < kSegBlks; ++b) {
            // Adversarial policy: always try to open a new page unless blocked by pigeonhole guard
            const bool blocked = (n_open > 0) && (n_pages >= kMaxPagesPerSeg || pigeonhole_evict_blocked(n_open, lost_cap));
            if (blocked) {
                // Force merge into slot 0
                cnt[0]++;
                if (cnt[0] >= kMaxBlksPerPage) {
                    cnt[0] = cnt[n_open - 1];
                    --n_open;
                }
            } else if (n_open < kWOpen) {
                cnt[n_open++] = 1;
                ++n_pages;
            } else {
                // Evict slot 0 (worst-case cnt == 1 -> loses 3 block slots)
                lost_cap += (kMaxBlksPerPage - cnt[0]);
                cnt[0] = 1;
                ++n_pages;
            }
        }
        CHECK(n_pages <= kMaxPagesPerSeg);
    }

    if (g_fail) {
        std::fprintf(stderr, "ink_hip_mapped_attn_test: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("ink_hip_mapped_attn_test: ok\n");
    return 0;
}
