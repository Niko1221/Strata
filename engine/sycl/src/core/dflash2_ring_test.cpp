// sycl/src/core/dflash2_ring_test.cpp - DF2-SYCL: the drafter's ring log on an Intel GPU.  A drafter with the real Q4_0 pack and a random head fills its K/V ring past
// the wrap (positions 0..2999 of one conversation), the ring is snapshotted, a longer turn overwrites part of it (3000..3199), and a request that resumes at
// 3000 asks begin_request for the window [n - 2047, 3000): the slots a later position took must be rebuilt from the log, bitwise the original rows.  Then another
// conversation takes the ring (the first one is parked in the stash), and the first comes back: the whole window is rebuilt.
//   dflash2_ring_test PACK
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/core/dflash2.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dflash2.hpp"
#ifdef STRATA_Q4_LITE
#include "../qwen4_bmg.hpp"
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using strata::core::Dflash2Drafter;

namespace strata::core {
// Copy the same quantized codes and scales as rebuild(), without exposing
// the ring's private log to callers of the inference API.
struct Dflash2RingProbe {
#ifdef STRATA_Q4_LITE
    static bool round_positions(Dflash2Drafter& d) {
        if (!d.q4s_prompt_) return true;
        constexpr int ctx = Dflash2Drafter::kMaxCtxRows, block = Dflash2Drafter::kRows;
        int32_t pos[ctx + block];
        float wanted[(ctx + block) * 128], actual[(ctx + block) * 128];
        const bool previous = qwen4_bmg::resident_serving.exchange(true);
        bool equal = true;
        // Reuse one through eight rows. Cross the ring boundary, jump
        // forward, rewind and follow a context-only update.
        for (int start : {0, 2047, 32768, 1}) {
            int p = start;
            for (int n : {3, 1, 2, 3, 4, 5, 6, 7, 8, ctx, 2}) {
                for (int i = 0; i < ctx; ++i) pos[i] = p + std::min(i, n - 1);
                for (int i = 0; i < block; ++i) pos[ctx + i] = p + n + i;
                d.stage(n, p, n == ctx ? 0 : block, p + n, 117);
                d.cs_->memcpy(actual, d.rt_ctx_, sizeof(actual)).wait_and_throw();
                kernels::df2_rope_table_cpu(pos, ctx + block, d.theta_, wanted);
                equal &= std::memcmp(actual, wanted, sizeof(actual)) == 0;
                p += n;
            }
        }
        qwen4_bmg::resident_serving.store(previous);
        return equal;
    }

#endif
    static bool rows(const Dflash2Drafter& d, int start, int n, std::vector<uint8_t>& bytes) {
        const size_t codes = d.N_, scales = (d.N_ / 32) * sizeof(float);
        bytes.resize(n * (codes + scales));
        for (int i = 0; i < n; ++i) {
            const int pos = start + i;
            if (!d.cur_.logged(pos)) return false;
            const auto& chunk = *d.cur_.chunks[pos / d.kLogChunk];
            const size_t row = pos % d.kLogChunk;
            auto* dst = bytes.data() + i * (codes + scales);
            std::memcpy(dst, chunk.q.data() + row * codes, codes);
            std::memcpy(dst + codes, chunk.d.data() + row * (d.N_ / 32), scales);
        }
        return true;
    }
};
} // namespace strata::core

static uint32_t rs = 777;
static float frand() { rs = rs * 1664525u + 1013904223u; return (float) ((rs >> 8) & 0xffff) / 65536.0f - 0.5f; }

static int g_fail = 0;
static void check(bool ok, const char* what) { std::printf("  %-100s %s\n", what, ok ? "ok" : "FAIL"); if (!ok) ++g_fail; }

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: dflash2_ring_test PACK\n"); return 2; }
    sycl::queue* q = &dpct::get_in_order_queue();
    std::printf("device: %s\n", q->get_device().get_info<sycl::info::device::name>().c_str());
    Dflash2Drafter d;
    std::string err;
    constexpr int width = strata::core::kCompiledGeometry.n_embd;
    if (width == 2048) d.enable_q4s_prompt();
    if (!d.load(argv[1], 0, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    if (d.n_embd() != width) return 2;
#ifdef STRATA_Q4_LITE
    if (!strata::core::Dflash2RingProbe::round_positions(d)) {
        std::fprintf(stderr, "draft RoPE mismatch after a window slide or position change\n");
        return 1;
    }
#endif
    const int HR = 4096, RB = width / 32 * 34;
    std::vector<uint8_t> hw((size_t) HR * RB);
    for (auto& b : hw) b = (uint8_t) (rs = rs * 1664525u + 1013904223u, rs >> 12);
    for (size_t r = 0; r < (size_t) HR * (width / 32); ++r) { hw[r * 34] = 0x00; hw[r * 34 + 1] = 0x1c; }   // finite scales
    uint8_t* head = sycl::malloc_device<uint8_t>(hw.size(), *q);
    q->memcpy(head, hw.data(), hw.size()).wait();
    auto embed = [](const int32_t*, int n, float* out, sycl::queue* s) { s->memset(out, 0, (size_t) n * width * 4); };
    if (!d.bind_raw(embed, head, 8, HR, {}, err)) { std::fprintf(stderr, "bind: %s\n", err.c_str()); return 1; }
    const int TAPN = (int) d.tap_layers().size() * width, CH = width == 2048 ? 531 : 64;
    float* taps = sycl::malloc_device<float>((size_t) CH * TAPN, *q);
    std::vector<float> ht((size_t) CH * TAPN);
    auto feed = [&](const std::vector<int32_t>& ids, int64_t p0, int64_t p1) {
        for (int64_t p = p0; p < p1; p += CH) {
            const int m = (int) std::min<int64_t>(CH, p1 - p);
            for (auto& v : ht) v = frand() * 2.0f;
            q->memcpy(taps, ht.data(), (size_t) m * TAPN * 4).wait();
            if (!d.context(taps, m, p, err)) { std::fprintf(stderr, "context: %s\n", err.c_str()); std::exit(1); }
            d.note_rows(ids.data() + p, m, p);
        }
    };
    std::vector<int32_t> big(4000), other(1000);
    for (int i = 0; i < 4000; ++i) big[(size_t) i] = (i * 7919) % 5000;
    for (int i = 0; i < 1000; ++i) other[(size_t) i] = (i * 104729 + 17) % 5000;
    std::printf("ring log %s\n", d.ring_log_on() ? "on" : "OFF");

    d.reset();
    bool cold = false;
    d.begin_request(big.data(), 3031, 0, &cold);
    feed(big, 0, 3000);
    std::vector<float> kvA, kvB, kvC;
    std::vector<int64_t> tgA, tgB, tgC;
    if (!d.debug_ring(kvA, tgA, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    feed(big, 3000, 3200);   // a longer turn: positions 3000..3199 take the slots of 936..1135
    const size_t per = kvA.size() / (5 * 2);  // K and V per draft layer
    const size_t kv_heads = per / (Dflash2Drafter::kRing * 128);
    auto compare = [&](const std::vector<float>& kv, const std::vector<int64_t>& tg, int64_t lo, int64_t hi, const char* what) {
        int64_t bad_tag = 0, bad_kv = 0;
        for (int64_t p = lo; p < hi; ++p) {
            const int s = (int) (p % Dflash2Drafter::kRing);
            if ((tg[(size_t) s] & 0xffffffffll) != p) { ++bad_tag; continue; }
            bool differs = false;
            for (int l = 0; l < 5 && !differs; ++l)
                for (int kvsel = 0; kvsel < 2 && !differs; ++kvsel)
                    for (size_t h = 0; h < kv_heads && !differs; ++h) {
                        const size_t off = ((size_t) l * 2 + kvsel) * per + ((size_t) h * Dflash2Drafter::kRing + s) * 128;
                        if (std::memcmp(&kv[off], &kvA[off], 128 * 4) != 0) differs = true;
                    }
            if (differs) ++bad_kv;
        }
        char b[200];
        std::snprintf(b, sizeof b, "%s: positions %lld..%lld, %lld wrong tags, %lld K/V rows differ from the original update", what, (long long) lo, (long long) hi - 1,
                      (long long) bad_tag, (long long) bad_kv);
        check(bad_tag == 0 && bad_kv == 0, b);
    };
    if (!d.debug_ring(kvB, tgB, err)) return 1;
    {
        int64_t bad = 0;
        for (int64_t p = 983; p < 1136; ++p) if ((tgB[(size_t) (p % Dflash2Drafter::kRing)] & 0xffffffffll) != p) ++bad;
        check(bad > 0, "before the request, slots of positions 983..1135 hold later positions (the test can tell)");
    }
    d.begin_request(big.data(), 3030, 3000, &cold);
    std::printf("  repeat/rewind: rebuilt %lld rows (missing %lld) in %.2f ms, cold %d\n", (long long) d.last_rebuilt, (long long) d.last_missing, d.last_ms, (int) cold);
    check(d.last_rebuilt > 0 && d.last_missing == 0 && !cold, "begin_request rebuilt rows from the log, none missing, not cold");
    if (!d.debug_ring(kvC, tgC, err)) return 1;
    compare(kvC, tgC, 3030 - 2047, 3000, "after the rebuild");

    // another conversation takes the ring; the first one is parked, then comes back
    d.begin_request(other.data(), 400, 0, &cold);
    feed(other, 0, 400);
    check(d.ring_stats.stash_stores >= 1, "another conversation starting at 0: the first lineage is kept in the stash as a branch");
    d.begin_request(big.data(), 3030, 3000, &cold);
    std::printf("  parked lineage back: rebuilt %lld rows (missing %lld) in %.2f ms, swapped %d, cold %d\n", (long long) d.last_rebuilt, (long long) d.last_missing, d.last_ms, (int) d.last_swapped, (int) cold);
    check(d.last_swapped && d.last_rebuilt >= 1900 && d.last_missing == 0 && !cold, "the parked lineage came back, the whole window rebuilt, none missing");
    if (!d.debug_ring(kvC, tgC, err)) return 1;
    compare(kvC, tgC, 3030 - 2047, 3000, "after the parked lineage came back");

    // an edited prompt: the history differs at 2500, resume 2800: not covered, no stash match: starts over, cold
    std::vector<int32_t> edit = big;
    edit[2500] ^= 1;
    d.begin_request(edit.data(), 2830, 2800, &cold);
    check(cold || d.last_missing > 0, "an edited conversation: the drafter reports it has no log of the window (cold)");
    // Compare the batched context write to the original at-most-eight-row
    // calls with identical taps, including an odd tail and a ring wrap.
    const int panel_rows = width == 2048 ? 2047 : 73;
    std::vector<float> panel(size_t(panel_rows) * TAPN);
    for (auto& x : panel) x = frand();
    auto* dpanel = sycl::malloc_device<float>(panel.size(), *q);
    q->memcpy(dpanel, panel.data(), panel.size() * sizeof(float)).wait_and_throw();
    // Each call continues the preceding one. The third crosses a log
    // chunk boundary. Reuse the ring slots, then force a replay of all
    // three updates from the log to catch a stale panel or tail.
    if (width == 2048) {
        constexpr int total = 64 + 65 + 128;
        std::vector<uint8_t> ref_log, got_log;
        d.reset();
        for (int i = 0; i < total; i += 8)
            if (!d.context(dpanel + size_t(i) * TAPN, std::min(8, total - i), i, err)) return 1;
        if (!d.debug_ring(kvA, tgA, err) || !strata::core::Dflash2RingProbe::rows(d, 0, total, ref_log)) return 1;
        d.reset();
        int start = 0;
        for (int n : {64, 65, 128}) {
            if (!d.context(dpanel + size_t(start) * TAPN, n, start, err)) return 1;
            d.note_rows(big.data() + start, n, start);
            if (!d.debug_ring(kvC, tgC, err)) return 1;
            compare(kvC, tgC, 0, start + n, "continued batched update");
            start += n;
        }
        check(strata::core::Dflash2RingProbe::rows(d, 0, total, got_log) && got_log == ref_log,
              "64, 65 and 128 rows: logged codes and scales match eight-row calls byte for byte");
        if (!d.context(dpanel + size_t(total) * TAPN, total, Dflash2Drafter::kRing, err)) return 1;
        if (!d.begin_request(big.data(), total + 1, total, &cold)) return 1;
        check(!cold && d.last_rebuilt == total && d.last_missing == 0, "all 257 overwritten rows rebuilt from the log");
        if (!d.debug_ring(kvC, tgC, err)) return 1;
        compare(kvC, tgC, 0, total, "after 64/65/128-row log replay");
    }
    // Cover a ring wrap and the end of a full 32K prompt.
    std::vector<int> starts{Dflash2Drafter::kRing - 13};
    if (width == 2048) starts.push_back(32768 - panel_rows);
    for (int start : starts) {
        d.reset();
        for (int i = 0; i < panel_rows; i += 8) {
            if (!d.context(dpanel + size_t(i) * TAPN, std::min(8, panel_rows - i), start + i, err)) return 1;
        }
        if (!d.debug_ring(kvA, tgA, err)) return 1;
        d.reset();
        if (!d.context(dpanel, panel_rows, start, err) || !d.debug_ring(kvC, tgC, err)) return 1;
        compare(kvC, tgC, start, start + panel_rows, "batched context vs eight-row calls");
    }
    sycl::free(dpanel, *q);
    sycl::free(taps, *q);
    sycl::free(head, *q);
    std::printf("%s\n", g_fail ? "SOME CHECKS FAILED" : "ALL RING CHECKS PASSED");
    return g_fail ? 1 : 0;
}
