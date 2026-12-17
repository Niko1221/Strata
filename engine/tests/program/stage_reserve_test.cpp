// tests/program/stage_reserve_test.cpp - #3702: the later-stage reserve arithmetic of the layer split search.
// reserve_mib / room_bytes must equal generate.cpp's `stage_room` expression as it was written there. (The unused
// window-term proposal and its checks are in research/stage-reserve-proposal/.)
#include "strata/program/stage_reserve.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>
#include <memory>
#include <string>

using namespace strata::program::stage_reserve;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_fail;
}

// the expression as it stood in generate.cpp before the move (kWindowMib, kDrafterMib, kPipeSnapMib, kPipeWindowMib)
int64_t legacy_room(int64_t fb, int64_t vram_reserve_mib, int64_t vram_reserve_later_mib, int64_t pf, bool later, bool drafter,
                    int64_t pipeline_windows) {
    const int64_t kWin = 96, kDrafter = 1000;
    const int64_t kPipeWindow = pipeline_windows > 0 ? 160 : 0;
    const int64_t kPipeSnap = pipeline_windows >= 2 ? 96 : 0;
    const int64_t base_reserve = later && vram_reserve_later_mib >= 0 ? vram_reserve_later_mib : vram_reserve_mib;
    const int64_t reserve = (base_reserve + pf + (later ? kWin : kPipeSnap) + kPipeWindow + (drafter ? kDrafter : 0)) << 20;
    return std::max<int64_t>(fb - reserve, 0);
}
}  // namespace

int main() {
    {
        struct Stage { int dev; } later{3};
        std::vector<Stage*> stages;
        check(stage_device(2, stages, 0) == 2, "nonzero unsplit primary");
        stages.push_back(&later);
        check(stage_device(2, stages, 0) == 2 && stage_device(2, stages, 1) == 3, "stage device map");
        struct Draft {
            int dev, bytes;
            int device() const { return dev; }
        } main{2, 100}, unloaded{-1, 0};
        std::vector<std::unique_ptr<Draft>> clones;
        for (int b = 0; b < 2; ++b) clones.push_back(std::make_unique<Draft>(Draft{2, 11}));
        int live = 0;
        for (int b = -1; b < 2; ++b) {
            auto* d = draft_owner(main, clones, b, stage_device(2, stages, 0), true);
            if (d) live += d->bytes;
            check(!draft_owner(main, clones, b, 3, true), "no draft bytes on another card");
            check(!draft_owner(main, clones, b, 2, false), "same-card split counts each owner once");
        }
        check(live == 122 && !draft_owner(main, clones, 2, 2, true) && !draft_owner(unloaded, clones, -1, 2, true),
              "retained fallback pack and allocated clones only");
        std::printf("slot primary=%d second=%d retained draft bytes=%d\n", stage_device(2, stages, 0),
                    stage_device(2, stages, 1), live);
    }
    // Fail on the second stage after stage zero succeeded. Include a
    // partial init with one complete QSA state, one with just host_step
    // and a zero-initialized suffix. Global ordinals start at 3 on stage 1.
    for (int fit : {0, 1, 2, 3}) for (bool partial : {false, true}) {
        struct Slot {
            int qsa_ord0, qsa_alloc = 3, *qsa_states, arena;
        };
        std::vector<std::unique_ptr<Slot>> stages[2];
        int live = 0, arenas = 0;
        for (int k = 0; k < 2; ++k) {
            for (int b = 0; b < 4; ++b) {
                const bool fail = k == 1 && b == fit;
                if (fail && !partial) break;  // arena allocation failed
                auto slot = std::make_unique<Slot>();
                slot->arena = k + 2;
                ++arenas;
                slot->qsa_ord0 = 3 * k;
                slot->qsa_states = new int[slot->qsa_ord0 + 3]();
                for (int j = 0; j < 3; ++j) {
                    const int n = fail && j > 0 ? (j == 1 ? 1 : 0) : 3;
                    slot->qsa_states[slot->qsa_ord0 + j] = n;
                    live += n;
                }
                stages[k].push_back(std::move(slot));
                if (fail) break;
            }
        }
        auto trim = [&](int keep) {
            for (int k = 0; k < 2; ++k)
                check(trim_slots(stages[k], keep, [&](int n) { live -= n; return true; },
                                 [&](int dev) { --arenas; return dev == k + 2; }), "release on owning device");
            check(arenas == 2 * keep && live == 18 * keep, "only retained slots own memory");
        };
        const int keep = fit < 2 ? 0 : fit;
        trim(keep);
        std::printf("slot rollback stage=1 fit=%d partial=%d arenas=%d pinned_buffers=%d\n", fit, (int) partial, arenas, live);
        trim(keep);  // no double free
        if (keep == 3) trim(2);  // window trim
        trim(0);
    }
    {
        constexpr uint64_t mib = 1ull << 20;
        const auto main = df2_budget(700*mib, 80*mib, 640, 100*mib, 4*mib, 0, true);
        for (int fit : {0, 1, 2}) {
            SlotDrafts drafts{true, true, false, 0};
            const int slots = drafts.admit(fit);
            const auto device = main.fit((940 + slots*84)*mib, 1408, slots, false, true, false, true, 0);
            check(device == Df2Budget::Fit::All, "main drafter still admitted");
            check(slots == (fit == 2 ? 2 : 0), "fewer than two sessions selects solo");
            check(drafts.enabled == (fit == 2) && drafts.df2 == (fit == 2), "solo disables slot verifier widths");
            check(drafts.clone_df2(slots) == (fit == 2), "no clone or front access on an empty slot list");
            const int clones = drafts.clone_df2(slots) ? slots : 0;
            std::printf("DF2 requested=2 fit=%d effective=%d main=%d clones=%d\n",
                        fit, slots, (int) (device == Df2Budget::Fit::All), clones);
        }
        SlotDrafts piped{true, false, true, 3};
        check(!piped.admit(1) && !piped.enabled && !piped.df2 && !piped.piped && !piped.proposals,
              "slot allocation failure also clears piped MTP proposals");
        SlotDrafts reduced{true, true, false, 0};
        check(!reduced.clone_df2(0) && !reduced.clone_df2(1) && reduced.admit(3) == 3 && reduced.clone_df2(3),
              "a reduced batch with at least two slots keeps its drafters");
    }
    check(sessions(123, 0) == 123, "solo arena");
    check(sessions(123, 4) == 615, "main plus four complete arenas");
    check(sessions(123, 4, 9) == 651, "slot drafts on their owning stage only");
    check(sessions(UINT64_MAX, 2) == INT64_MAX / 4 && sessions(1, -1) == INT64_MAX / 4 &&
          sessions(1, INT32_MAX, 1ull << 46) == INT64_MAX / 4, "invalid counts cannot wrap into available room");
    {
        const uint64_t live = 302120960 + 2 * 524288, stash = 256ull << 20;
        auto df = df2_budget(1, 1, 640, 0, 1, 0, true);
        df.reserve_lineage(live, stash);
        check(df.main_pageable == live + stash && df.slot_pageable == live, "only main parks branches");
        auto solo = df2_budget(1, 1, 640, 0, 1, 0, false);
        solo.reserve_lineage(live, stash);
        check(!solo.slot_pageable && solo.main_pageable == live + stash, "no ghost slot logs");
    }
    // the same numbers as the old expression over a grid of settings
    long cases = 0;
    for (int64_t fb : {int64_t(0), int64_t(500) << 20, int64_t(3000) << 20, int64_t(15) << 30})
        for (int64_t vr : {int64_t(0), int64_t(700), int64_t(1280)})
            for (int64_t vl : {int64_t(-1), int64_t(0), int64_t(1400)})
                for (int64_t pf : {int64_t(0), int64_t(160 + 4096 * 680 / 1024)})
                    for (int later = 0; later < 2; ++later)
                        for (int dr = 0; dr < 2; ++dr)
                            for (int64_t pw : {int64_t(0), int64_t(1), int64_t(2)}) {
                                Inputs in;
                                in.base_reserve_mib = later && vl >= 0 ? vl : vr;
                                in.prompt_buffers_mib = pf;
                                in.later = later != 0;
                                in.drafter = dr != 0;
                                in.pipe_window_mib = pw > 0 ? 160 : 0;
                                in.pipe_snap_mib = pw >= 2 ? 96 : 0;
                                ++cases;
                                check(room_bytes(fb, in) == legacy_room(fb, vr, vl, pf, later != 0, dr != 0, pw),
                                      "room differs from the old expression (fb " + std::to_string(fb >> 20) + " MiB, reserve " +
                                          std::to_string(vr) + "/" + std::to_string(vl) + ", later " + std::to_string(later) + ")");
                            }
    // the configuration of #3702: default reserves (700), borrowed prompt buffers, CUDA1 = the last card with the drafter
    {
        Inputs in;
        in.base_reserve_mib = 700;
        in.later = true;
        in.drafter = true;
        check(reserve_mib(in) == 700 + 96 + 1000, "the last card of #3702 keeps 1796 MiB planned");
        in.drafter = false;
        check(reserve_mib(in) == 796, "a later card without the drafter keeps 796 MiB planned");
        in.later = false;
        check(reserve_mib(in) == 700, "the first card keeps the base reserve alone");
        in.pipe_snap_mib = 96;
        check(reserve_mib(in) == 796, "the first card books the pipeline's second GDN state");
    }
    // the same arithmetic with --vram-reserve-later-mib 1400 (the workaround that worked in #3702)
    {
        Inputs in;
        in.base_reserve_mib = 1400;
        in.later = true;
        check(reserve_mib(in) == 1496, "the workaround reserve: 1400 + 96");
    }
    // DFlash2 on the last card of a layer split: the cache step takes what it binds after the cache (its draft logits and, in
    // serve, the prompt staging) out of that stage's room, so the plan books it on the drafter's stage only.  2x 8 GB (RTX
    // 3060 Ti + RTX 3070 Ti), --vram-reserve-later-mib 5800, CUDA1 7578 MiB free at the search ("0.42 GiB free before its
    // session carve")
    {
        check(df2_after_mib(true) == 160 && df2_after_mib(false) == 48, "DFlash2 binds 48 MiB after the cache, 160 in serve");
        Inputs in;
        in.base_reserve_mib = 5800 + 256;
        in.later = true;
        in.drafter = true;
        const int64_t free_b = int64_t(7578) << 20;
        check((room_bytes(free_b, in) >> 20) == 426, "without DFlash2 the last card's plan is unchanged: 426 MiB");
        check(df2_search_mib(true) == 112 + 160, "the search books DFlash2's drafter over kDrafterMib and its after-cache bind");
        in.df2_bind_mib = df2_search_mib(true);
        check((room_bytes(free_b, in) >> 20) == 154, "with DFlash2 the last card's plan keeps 272 MiB more: 154 MiB");
        in.drafter = false;
        check(reserve_mib(in) == 5800 + 256 + 96, "a stage without the drafter books no DFlash2 term");
    }
    {
        constexpr uint64_t rows = 106299, width = 1408, subset = rows * (width + 4);
        constexpr uint64_t bind = 160ull << 20;
        // STRATA_MTP_FULL_HEAD=1 suppresses MTP's subset, never DFlash2's.
        constexpr uint64_t gather = 150094188;
        const auto independent = df2_single_bind_bytes(width, rows, false, false, true);
        const auto shared = df2_single_bind_bytes(width, rows, true, false, true);
        check(subset == gather && independent == bind + gather, "full MTP or no sharing: DFlash2 owns rows and IDs");
        check(shared == bind && independent - shared == gather, "shared MTP rows and IDs charged only once");
        check(df2_single_bind_bytes(width, 0, false, false, true) == bind, "native DFlash2 has no subset");
        check(df2_single_bind_bytes(width, rows, false, false, false) == gather + (48ull << 20),
              "CLI without staging still needs the independent subset");
        check(df2_single_bind_bytes(0, rows, false, true, true) == (112ull << 20) &&
              df2_single_bind_bytes(0, rows, true, true, true) == (112ull << 20),
              "early prefill alias binding leaves only the prompt buffers");
        const auto plan = df2_budget(700, 80, 0, 0, 0, rows, false);
        check(plan.peak(width, 0, false, true, false, true) == 780 + independent,
              "single-card admission and pending cache agree on DFlash2's own subset");
        std::printf("single DF2 independent=%llu shared=%llu subset_and_ids=%llu\n",
                    (unsigned long long) independent, (unsigned long long) shared, (unsigned long long) (independent - shared));
        check(df2_split_bind_bytes(width, rows, true, false, false, true) == 0, "last-card draft leaves first alone");
        check(df2_split_bind_bytes(width, rows, false, true, false, true) == subset + bind,
              "last-card draft reserves its gathered rows, IDs and staging once");
        check(df2_split_bind_bytes(width, rows, true, false, true, true) == subset + bind,
              "first-card draft keeps the peer copy and staging");
        check(df2_split_bind_bytes(width, rows, false, true, true, true) == subset,
              "head card needs temporary rows and IDs during the peer copy");
        check(df2_split_bind_bytes(width, rows, false, false, true, true) == 0, "middle stage has no draft head");
        check(df2_split_bind_bytes(width, 0, false, true, false, true) == bind, "native head needs no gathered copy");
    }
    {
        constexpr uint64_t mib = 1ull << 20;
        // 2 slots, one group. Main DFlash2 and its upload exist even with STRATA_BATCH_DF2=0.
        const auto solo = df2_budget(700*mib, 80*mib, 640, 200*mib, 4*mib, 0, false);
        check(solo.main_host == 640 && !solo.slot_host && !solo.slot_device, "main staging without slot drafters");
        check(solo.peak(1408, 2, false, true, false, true) == 980*mib, "upload overlaps only the main arena");
        const auto clones = df2_budget(700*mib, 80*mib, 640, 200*mib, 4*mib, 0, true);
        check(clones.main_host + 2 * clones.slot_host == 1920, "one main and two clone staging allocations");
        const uint64_t mtp = 1000*mib;
        const uint64_t df2 = (700+80+2*(80+4)+160)*mib;
        check(clones.peak(1408, 2, false, true, false, true, mtp) == df2 + mtp, "colocated MTP and DFlash2");
        check(clones.peak(1408, 2, true, false, true, true) == df2, "first-card DFlash2 and clones");
        check(clones.peak(1408, 2, false, true, true, true, mtp) == mtp, "last-card MTP stays reserved");
        check(clones.peak(1408, 2, false, false, true, true) == 0, "middle stage excludes both drafters");
    }
    {
        constexpr uint64_t mib = 1ull << 20;
        auto plan = df2_budget(700*mib, 80*mib, 640, 200*mib, 4*mib, 0, true);
        plan.reserve_context(5*mib, 1024, 80*mib, false, true);
        check(plan.main_host == 1664 && plan.slot_host == 1664 + 80*mib, "batch defer pins each clone only");
        check(plan.slot_device == 89*mib, "slot context, arena and logits");
        const uint64_t other = 2300*mib; // head, fallback and working cache
        const auto fit = [&](uint64_t free) { return plan.fit(free, 1408, 2, false, true, false, true, other); };
        const auto all = other + (780 + 160 + 5 + 2*89)*mib;
        const auto main = other + (780 + 200)*mib;
        check(fit(all) == Df2Budget::Fit::All, "single card exactly fits the full batch");
        check(fit(all - 1) == Df2Budget::Fit::Main && fit(main) == Df2Budget::Fit::Main,
              "short single card keeps main only");
        check(fit(main - 1) == Df2Budget::Fit::None, "upload alone can exceed free memory");
        auto solo = df2_budget(700*mib, 80*mib, 640, 200*mib, 4*mib, 0, false);
        solo.reserve_context(5*mib, 1024, 80*mib, true, true);
        check(solo.main_host == 1664 + 80*mib && !solo.slot_host && !solo.slot_device, "main defer without clones");
    }
    {
        // Five 20 MiB taps. At cut 22 the output of layer 21 belongs to
        // stage zero, but its block-input tap belongs to stage one.
        using Style = strata::core::tap_plan::Style;
        constexpr uint64_t mib = 1ull << 20;
        const std::vector<int> taps{0, 10, 21, 30, 42};
        const auto extra = [&](bool first, bool owner, Style style) {
            return df2_prompt_extra(taps, style, first ? 0 : 22, first ? 22 : 48, 48, 2560, true, owner, true);
        };
        check(extra(true, false, Style::Output) == 60*mib, "non-owner collects three outputs");
        check(extra(true, true, Style::Output) == 48*mib, "owner collects three outputs and a five-tap landing");
        check(extra(false, true, Style::Output) == 28*mib, "last owner collects two outputs and a landing");
        check(extra(true, false, Style::BlockInput) == 40*mib && extra(false, true, Style::BlockInput) == 48*mib,
              "block-input moves the boundary tap to the next stage");
        check(!df2_prompt_extra(taps, Style::Output, 0, 48, 48, 2560, true, true, false),
              "single card has no landing");
        check(!df2_prompt_extra(taps, Style::Output, 0, 22, 48, 2560, false, true, true), "no prompt staging in CLI");
    }
    // larger native MTP pack (e.g. Q4_0 / IQ4_NL: 1675 MiB instead of Q2_0's 1000 MiB)
    {
        Inputs in;
        in.base_reserve_mib = 1800;
        in.later = true;
        in.drafter = true;
        in.drafter_mib = 1675;
        check(reserve_mib(in) == 1800 + 96 + 1675, "custom drafter_mib applies when drafter is true");
        in.drafter = false;
        check(reserve_mib(in) == 1800 + 96, "custom drafter_mib ignored when drafter is false");
    }
    std::printf("stage_reserve_test: %ld cases, %s\n", cases, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
