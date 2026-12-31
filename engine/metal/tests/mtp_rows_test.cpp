// metal/tests/mtp_rows_test.cpp - the draft layer's prompt rows (strata/core/mtp_rows.hpp), on whole prompts: generate.cpp's prompt
// loop walked chunk by chunk (segments, --prefill auto calls, the prompt path's chunks; periodic, cut and tail checkpoints as
// generate.cpp saves them), the cells MtpDrafter::prefill computes marked, and every state a later request can start from - each
// checkpoint saved and the prompt's end - checked to have the cells its draft attention reads.  Host test: no device.
#undef NDEBUG
#include "strata/core/mtp_rows.hpp"
#include "strata/core/prompt_checkpoint_grid.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace mr = strata::core::mtp_rows;

namespace {

constexpr int64_t kReach = 2051;   // geo::BUD: the Metal draft attention at cell c reads [c - (kReach - 1), c]
constexpr int64_t kMaxT = 8;

struct Req {
    int64_t total = 0, resume = 0;   // the prompt's tokens; the cell this request starts reading at (a restored checkpoint)
    int64_t chunk = 2048;            // the prompt path's chunk (Window::prompt: STRATA_METAL_PROMPT_CHUNK)
    int64_t call = 0;                // --prefill auto: calls of this many rows (0: one call a segment)
    int64_t every = 0;               // --prompt-cache-every
    bool tail = false;               // --prompt-cache-tail
    int64_t short_read = 0;
    std::vector<std::pair<int64_t, bool>> cuts;   // segment ends before total (a turn / root / message / pin cut saves a checkpoint)
    int64_t window = kReach;         // MtpDrafter's window_
};

int g_fail = 0, g_cases = 0;

std::string name(const Req& r) {
    char b[256];
    std::snprintf(b, sizeof b, "total %lld resume %lld chunk %lld call %lld every %lld tail %d short %lld window %lld cuts %zu",
                  (long long) r.total, (long long) r.resume, (long long) r.chunk, (long long) r.call, (long long) r.every,
                  (int) r.tail, (long long) r.short_read, (long long) r.window, r.cuts.size());
    return b;
}

// one request's prompt read; returns the cells computed beyond the prompt's last window (the skip's cost)
int64_t walk(const Req& r, bool quiet = false) {
    ++g_cases;
    std::vector<char> have((size_t) r.total, 0);
    for (int64_t c = 0; c < r.resume; ++c) have[(size_t) c] = 1;   // (an earlier request's: restored with the checkpoint)
    std::vector<int64_t> saved;
    int64_t next_check = r.every > 0 ? r.resume + r.every : 0;
    bool tail_saved = !r.tail;
    std::vector<std::pair<int64_t, bool>> segs = r.cuts;
    segs.push_back({r.total, false});
    int64_t at = r.resume;
    for (const auto& [to, ckpt] : segs) {
        if (to <= at) continue;
        const int64_t cut_ckpt = ckpt ? to : 0;
        for (int64_t c0 = at; c0 < to;) {   // a call (--prefill auto) or the whole segment
            const int64_t c1 = r.call > 0 ? std::min(to, c0 + r.call) : to;
            for (int64_t p0 = c0; p0 < c1;) {   // its chunks (Window::prompt); a call under 32 rows: decode windows of kMaxT
                const int64_t C = c1 - c0 < 32 ? kMaxT : r.chunk;
                const int64_t T = std::min(C, c1 - p0);
                mr::Ahead ah;
                ah.pp_total = r.total;
                ah.cut = cut_ckpt;
                ah.periodic = next_check;
                ah.tail = r.tail && !tail_saved;
                ah.max_chunk = std::max(kMaxT, r.chunk);   // (metal prompt_chunk_max)
                const int64_t next = mr::next_checkpoint(ah, p0, T);
                const int64_t fn = mr::first_needed_for(r.window, r.total, 0, next, p0, T);
                for (int64_t c = std::max(p0, fn); c < p0 + T; ++c) have[(size_t) c] = 1;
                const int64_t done = p0 + T;
                // generate.cpp's on_chunk saves
                const bool periodic = r.every > 0 && done >= next_check;
                const bool tail = r.tail && !tail_saved && mr::tail_here(r.total, done, T, r.short_read);
                if (periodic || tail) saved.push_back(done);
                if (periodic) next_check = strata::core::next_periodic_checkpoint(r.resume, done, r.every);
                if (tail) tail_saved = true;
                p0 = done;
            }
            c0 = c1;
        }
        if (cut_ckpt > 0) saved.push_back(to);
        at = to;
    }
    saved.push_back(r.total);
    for (const int64_t L : saved) {
        int64_t miss = 0, first = -1;
        for (int64_t c = std::max<int64_t>(0, L - (kReach - 1)); c < L; ++c)
            if (!have[(size_t) c]) { ++miss; if (first < 0) first = c; }
        if (miss > 0) {
            ++g_fail;
            if (!quiet && g_fail <= 12)
                std::printf("FAIL %s: a restore at %lld reads %lld cells never computed (first %lld)\n", name(r).c_str(), (long long) L,
                            (long long) miss, (long long) first);
        }
    }
    int64_t extra = 0;
    for (int64_t c = r.resume; c < std::max<int64_t>(r.resume, r.total - kReach - mr::kMargin); ++c) extra += have[(size_t) c];
    return extra;
}

}  // namespace

int main() {
    // 1. --mtp-window: the Metal drafter keeps the attention's reach whatever the CUDA window says (a narrower window skipped cells
    //    the Metal attention reads: --mtp-window 1024 left 1,027 of them at the prompt's end)
    for (const int64_t w : {0LL, 256LL, 1024LL, 2050LL, 2051LL, 4096LL, 32768LL}) {
        ++g_cases;
        if (mr::metal_window(true, w, kReach) != kReach) { ++g_fail; std::printf("FAIL metal_window(on, %lld)\n", (long long) w); }
        Req r;
        r.total = 9000;
        r.window = mr::metal_window(true, w, kReach);
        walk(r);
    }
    if (mr::metal_window(false, 32768, kReach) != 0) { ++g_fail; std::printf("FAIL metal_window(off)\n"); }

    // 2. no checkpoint: only the last window (+ margin) is computed
    for (const int64_t total : {100LL, 2115LL, 5000LL, 70001LL}) {
        Req r;
        r.total = total;
        const int64_t extra = walk(r);
        ++g_cases;
        if (extra != 0) { ++g_fail; std::printf("FAIL %s: %lld cells before the last window computed\n", name(r).c_str(), (long long) extra); }
    }

    // 3. the grid: prompts, chunks, --prefill auto calls, periodic / tail / cut checkpoints, --short-read, a restored start
    for (const int64_t total : {1500LL, 2600LL, 4100LL, 7777LL, 9000LL, 16383LL, 33000LL})
        for (const int64_t chunk : {512LL, 1024LL, 2048LL, 4096LL})
            for (const int64_t call : {0LL, 1024LL})
                for (const int64_t every : {0LL, 2048LL, 8192LL})
                    for (const int tail : {0, 1})
                        for (const int64_t sr : {0LL, 64LL, 700LL})
                            for (const int64_t resume : {0LL, 1000LL})
                                for (int cutk = 0; cutk < 4; ++cutk) {
                                    if (every == 0 && tail) continue;   // (the tail needs --prompt-cache-every)
                                    Req r;
                                    r.total = total; r.chunk = chunk; r.call = call; r.every = every; r.tail = tail; r.short_read = sr;
                                    r.resume = resume;
                                    if (cutk == 1) r.cuts = {{total - 700, true}};               // a turn cut near the end
                                    if (cutk == 2) r.cuts = {{total - 3000, false}, {total - 20, true}};
                                    if (cutk == 3) r.cuts = {{resume + 300, true}, {total - 1500, true}};
                                    walk(r);
                                }

    // 4. the tail checkpoint's own case (the review finding): 1024-row calls, the tail one chunk before the end
    {
        Req r;
        r.total = 20 * 1024 + 900; r.chunk = 2048; r.call = 1024; r.every = 16384; r.tail = true;
        walk(r);
    }
    std::printf("mtp_rows: %d cases, %d failed\n", g_cases, g_fail);
    return g_fail == 0 ? 0 : 1;
}
