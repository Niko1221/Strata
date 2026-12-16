// src/program/batch_groups_test.cpp - how many pipelined slot groups --batch runs with (header-only, CPU).
//
//   1. `auto` picks the most groups, at most one per stage, that divide the slots;
//   2. a layer split with --batch >= 2 and no --batch-groups means `auto` (0.1.41);
//   3. --batch-mtp (or --adapt-async 1) turns that default into one group, and says which feature did it;
//      with STRATA_PIPED_MTP and one slot per group, --batch-mtp keeps the pipeline and drafts in it;
//   4. a number or `auto` given explicitly is honoured, with or without those features;
//   5. no layer split: the number given (1) stays;
//   6. STRATA_PIPE_ADAPT_EVERY: off unless a positive number; a round is due after N group windows, never with the tier
//      off, beside --adapt-async, while a prompt is read or while the last round's copies are in flight;
//   7. STRATA_PIPE_ADAPT_EVERY=auto: starts at kPipeAdaptStart; a round that moved nearly all it may halves the
//      interval, one that moved little doubles it, both within kPipeAdaptMin..kPipeAdaptMax.
#include "strata/program/batch_groups.hpp"
#include "strata/core/batch_rows.hpp"

#include <climits>
#include <cstdio>

namespace bg = strata::program::batch_groups;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
bg::Input in(int batch, int stages) {
    bg::Input i;
    i.batch = batch;
    i.later_stages = stages;
    return i;
}
}  // namespace

int main() {
    std::printf("batch_groups_test\n");
    check(bg::disable_default_self_commit("1", nullptr) && !bg::disable_default_self_commit("1", "1") &&
          !bg::disable_default_self_commit("1", "0") && !bg::disable_default_self_commit("0", nullptr),
          "pipeline request respects explicit self-commit");
    check(bg::mtp_fallback_rows(16, 2, 8, 16) == 16 && bg::mtp_fallback_rows(32, 2, 8, 16) == 16 &&
          bg::mtp_fallback_rows(4, 1, 8, 16) == 8, "fallback verifier capacity");
    int rows[16]; int64_t pos[16] = {};
    for (int i = 0; i < 16; ++i) rows[i] = i;
    const int fallback = bg::mtp_fallback_rows(16, 2, 8, 16);
    check(!strata::core::batch_rows_error(rows, 16, pos, 16, fallback, 0, true, 16) &&
          !strata::core::batch_rows_error(rows + 8, 8, pos, 16, fallback, 8, true, 16),
          "fallback verifier and handoff accept admissions and the second group");
    check(bg::wide_batch_rows(true, 8, 4, 16) == 16, "wide DF2: four slots can use all 16 rows");
    check(bg::wide_batch_rows(false, 8, 4, 16) == 8, "wide native MTP retains its prior reservation");
    check(bg::wide_batch_rows(true, 8, 4, 8) == 8, "narrow build stays at eight rows");
    for (int slot = 0; slot < 4; ++slot)
        check(bg::df2_extra_rows(12, 4, slot, 7, 7, 100, 100, 99) == 3, "T16 DF2: each of four slots gets three proposals");
    check(bg::df2_extra_rows(12, 4, 0, 7, 1, 100, 100, 99) == 1, "DF2 cannot consume proposals its configured drafter did not make");
    check(bg::df2_extra_rows(12, 4, 0, 7, 7, 2, 100, 99) == 2, "DF2 respects remaining output");
    check(bg::df2_extra_rows(12, 4, 0, 7, 7, 100, 1, 99) == 1, "DF2 respects remaining context");
    check(bg::df2_extra_rows(12, 4, 0, 7, 7, 100, 100, 0) == 0, "DF2 respects explicit cap");
    check(bg::df2_extra_rows(12, 0, 0, 7, 7, 100, 100, 99) == 0, "DF2 handles no active slots");
    check(bg::auto_groups(0, 4) == 1, "auto: no layer split, one group");
    check(bg::auto_groups(1, 2) == 2 && bg::auto_groups(1, 4) == 2 && bg::auto_groups(1, 3) == 1,
          "auto: two GPUs, 2 groups when the slots divide by 2");
    check(bg::auto_groups(3, 8) == 4 && bg::auto_groups(3, 6) == 3 && bg::auto_groups(3, 2) == 2,
          "auto: at most one group per GPU, and a divisor of the slots");

    {   // the 0.1.41 default
        const auto r = bg::resolve(in(2, 1));
        check(r.groups == 2 && r.from_auto && r.serial == bg::Serial::None, "layer split, --batch 2, nothing given: 2 groups");
    }
    {
        const auto r = bg::resolve(in(1, 1));
        check(r.groups == 1 && !r.from_auto, "--batch 1: no default");
    }
    {
        const auto r = bg::resolve(in(2, 0));
        check(r.groups == 1 && !r.from_auto, "no layer split: one group");
    }

    {   // the production shape: parallel 2 on a 2-GPU split with --batch-mtp
        bg::Input i = in(2, 1);
        i.batch_mtp = true;
        auto r = bg::resolve(i);
        check(r.groups == 2 && r.from_auto && r.serial == bg::Serial::None && r.mtp_dropped,
              "--batch-mtp, nothing given: the pipeline wins, --batch-mtp is dropped");
        i.mtp_serial = true;
        r = bg::resolve(i);
        check(r.groups == 1 && r.from_auto && r.serial == bg::Serial::BatchMtp && r.would_be == 2 && !r.mtp_dropped,
              "STRATA_BATCH_MTP_SERIAL: one group, because of --batch-mtp");
        check(bg::serial_what(r.serial)[0] == '-', "the reason names the feature");
    }
    {   // STRATA_PIPED_MTP: the pipelined groups draft too, with any number of slots per group
        bg::Input i = in(4, 3);
        i.batch_mtp = true;
        i.mtp_piped = true;
        auto r = bg::resolve(i);
        check(r.groups == 4 && r.mtp_piped && !r.mtp_dropped && r.serial == bg::Serial::None,
              "STRATA_PIPED_MTP, 4 slots on 4 GPUs: 4 groups of 1 slot, and the drafts stay");
        i.batch = 8;   // two slots per group: the group's window carries both slots' rows, each with its own drafts
        r = bg::resolve(i);
        check(r.groups == 4 && r.mtp_piped && !r.mtp_dropped && r.serial == bg::Serial::None,
              "STRATA_PIPED_MTP, 8 slots on 4 GPUs: 4 groups of 2 slots, and the drafts stay");
        i.batch = 4;
        i.mtp_serial = true;   // asked for the serial windows: those win
        r = bg::resolve(i);
        check(r.groups == 1 && !r.mtp_piped && r.serial == bg::Serial::BatchMtp,
              "STRATA_PIPED_MTP with STRATA_BATCH_MTP_SERIAL: one serial group");
        i.mtp_serial = false;
        i.batch_mtp = false;
        r = bg::resolve(i);
        check(r.groups == 4 && !r.mtp_piped && !r.mtp_dropped, "STRATA_PIPED_MTP without --batch-mtp: nothing to draft");
        i.batch_mtp = true;
        i.set = true;
        i.given = 1;   // one group: the serial windows, where --batch-mtp's own drafts run
        r = bg::resolve(i);
        check(r.groups == 1 && !r.mtp_piped && !r.mtp_dropped, "STRATA_PIPED_MTP, --batch-groups 1: the serial path, --batch-mtp runs there");
    }
    {   // 0.1.49.2 port: --batch-groups given EXPLICITLY (a number or `auto`) must not silently
        // drop the drafts: the operator asked for those groups, and one slot per group still drafts.
        bg::Input i = in(4, 3);
        i.batch_mtp = true;
        i.mtp_piped = true;
        i.set = true;
        i.auto_given = true;   // --batch-groups auto
        i.given = 4;
        auto r = bg::resolve(i);
        check(r.groups == 4 && r.mtp_piped && !r.mtp_dropped && r.serial == bg::Serial::None,
              "STRATA_PIPED_MTP, --batch-groups auto given: 4 groups of 1 slot, and the drafts stay");
        i.auto_given = false;  // --batch-groups 4
        r = bg::resolve(i);
        check(r.groups == 4 && r.mtp_piped && !r.mtp_dropped && r.serial == bg::Serial::None,
              "STRATA_PIPED_MTP, --batch-groups 4 given: 4 groups of 1 slot, and the drafts stay");
        i.given = 2;           // two slots per group: the group's window carries both slots' rows
        r = bg::resolve(i);
        check(r.groups == 2 && r.mtp_piped && !r.mtp_dropped,
              "STRATA_PIPED_MTP, --batch-groups 2 given: 2 groups of 2 slots, and the drafts stay");
    }
    {   // 0.2.7: two NVIDIA cards pipeline by default; the serial default is opt-in (STRATA_BATCH_GROUPS_NV_SERIAL=1, STRATA_DEFAULTS=026)
        check(!bg::nv_serial_wanted(nullptr, false), "NV_SERIAL unset: the pipeline");
        check(!bg::nv_serial_wanted("", false), "NV_SERIAL empty: the pipeline");
        check(!bg::nv_serial_wanted("0", false), "NV_SERIAL=0: the pipeline");
        check(bg::nv_serial_wanted("1", false), "NV_SERIAL=1: serial");
        check(bg::nv_serial_wanted("yes", false), "NV_SERIAL=yes: serial");
        check(bg::nv_serial_wanted(nullptr, true), "STRATA_DEFAULTS=026: serial (v0.2.6's behaviour)");
        check(!bg::nv_serial_wanted("0", true), "an explicit NV_SERIAL=0 wins over STRATA_DEFAULTS=026");
        check(bg::nv_serial_wanted("", true), "NV_SERIAL empty and STRATA_DEFAULTS=026: serial");
        bg::Input i = in(4, 1);
        i.nv_serial_faster = bg::nv_serial_wanted(nullptr, false);
        auto r = bg::resolve(i);
        check(r.groups == 2 && r.serial == bg::Serial::None, "2 cards, 4 slots, nothing given: 2 pipelined groups, whatever the residency");
    }
    {   // STRATA_PIPED_MTP unset: nothing changes, whatever --batch-mtp and the groups say
        bg::Input i = in(4, 1);
        i.batch_mtp = true;
        auto r = bg::resolve(i);
        check(r.groups == 2 && !r.mtp_piped && r.mtp_dropped && r.serial == bg::Serial::None,
              "unset, --batch-mtp, nothing given: the pipeline wins, the drafts are dropped (as before)");
        i.set = true;
        i.given = 2;
        r = bg::resolve(i);
        check(r.groups == 2 && !r.mtp_piped && !r.mtp_dropped, "unset, --batch-mtp, --batch-groups 2: not 'dropped' here (as before)");
        i.given = 1;
        r = bg::resolve(i);
        check(r.groups == 1 && !r.mtp_piped && !r.mtp_dropped, "unset, --batch-mtp, --batch-groups 1: serial windows keep the drafts");
        i.set = false;
        i.mtp_serial = true;
        r = bg::resolve(i);
        check(r.groups == 1 && !r.mtp_piped && !r.mtp_dropped && r.serial == bg::Serial::BatchMtp,
              "unset, STRATA_BATCH_MTP_SERIAL: one serial group (as before)");
    }
    {
        bg::Input i = in(2, 1);
        i.adapt_async = true;
        const auto r = bg::resolve(i);
        check(r.groups == 1 && r.serial == bg::Serial::AdaptAsync, "--adapt-async 1, nothing given: one group");
    }
    {
        bg::Input i = in(2, 1);
        i.batch_mtp = true;
        i.adapt_async = true;
        check(bg::resolve(i).serial == bg::Serial::AdaptAsync, "both: --adapt-async 1 still gives one group");
        i.mtp_serial = true;
        check(bg::resolve(i).serial == bg::Serial::BatchMtp, "both with STRATA_BATCH_MTP_SERIAL: --batch-mtp is named");
    }
    {   // nothing to give way: the slots do not divide, so auto is one group anyway and there is nothing to say
        bg::Input i = in(3, 1);
        i.batch_mtp = true;
        const auto r = bg::resolve(i);
        check(r.groups == 1 && r.serial == bg::Serial::None && r.would_be == 1, "auto would be 1 group anyway: no reason");
    }
    {   // PROPOSED NVIDIA default: two cards, nothing given: serial windows (measured +12..16% on 2x A4000)
        bg::Input i = in(4, 1);
        i.nv_serial_faster = true;
        auto r = bg::resolve(i);
        check(r.groups == 1 && r.from_auto && r.serial == bg::Serial::TwoCardsSerialFaster && r.would_be == 2,
              "nv_serial_faster, 2 cards, 4 slots, nothing given: one group, named");
        check(bg::serial_what(r.serial)[0] == 's', "the reason names the measurement");
        check(bg::resolve(in(4, 1)).groups == 2, "flag off: the pipeline default stays");
        i = in(8, 1); i.nv_serial_faster = true;   // measured too: +15%
        check(bg::resolve(i).groups == 1, "8 slots (measured +15%): serial too");
        i = in(4, 3); i.nv_serial_faster = true;
        check(bg::resolve(i).groups == 4, "4 cards (not measured): the pipeline stays");
        i = in(4, 1); i.nv_serial_faster = true; i.batch_mtp = true;
        check(bg::resolve(i).groups == 2 && bg::resolve(i).mtp_dropped, "with --batch-mtp the 0.1.43.1 rule is unchanged");
        i = in(4, 1); i.nv_serial_faster = true; i.set = true; i.auto_given = true;
        check(bg::resolve(i).groups == 2, "--batch-groups auto given: the pipeline");
        i.auto_given = false; i.given = 2;
        check(bg::resolve(i).groups == 2, "--batch-groups 2 given: 2");
    }
    {   // explicit values are honoured
        bg::Input i = in(4, 1);
        i.set = true;
        i.given = 2;
        i.batch_mtp = true;
        i.adapt_async = true;
        const auto r = bg::resolve(i);
        check(r.groups == 2 && !r.from_auto && r.serial == bg::Serial::None, "--batch-groups 2 with --batch-mtp: 2");
        i.given = 1;
        check(bg::resolve(i).groups == 1, "--batch-groups 1: 1 (the opt-out)");
        i.given = 4;   // not checked here: generate.cpp refuses what does not divide
        check(bg::resolve(i).groups == 4, "--batch-groups 4 is returned as given");
    }
    {
        bg::Input i = in(2, 1);
        i.set = true;
        i.auto_given = true;
        i.batch_mtp = true;
        const auto r = bg::resolve(i);
        check(r.groups == 2 && r.from_auto && r.serial == bg::Serial::None,
              "--batch-groups auto with --batch-mtp: auto asked for the pipeline, 2 groups");
    }
    {
        bg::Input i = in(2, 0);
        i.set = true;
        i.given = 2;
        check(bg::resolve(i).groups == 2, "an explicit number without a split is returned (the engine warns)");
    }

    // STRATA_PIPE_ADAPT_EVERY
    check(bg::pipe_adapt_every(nullptr) == 0 && bg::pipe_adapt_every("") == 0 && bg::pipe_adapt_every("0") == 0,
          "pipe adapt: unset, empty or 0 is off");
    check(bg::pipe_adapt_every("-5") == 0 && bg::pipe_adapt_every("off") == 0, "pipe adapt: negative or not a number is off");
    check(bg::pipe_adapt_every("128") == 128 && bg::pipe_adapt_every("1") == 1, "pipe adapt: a positive number is the interval");
    {
        bg::PipeAdapt p;
        p.every = 128;
        p.tier_on = true;
        p.windows = 127;
        check(!bg::pipe_adapt_due(p), "pipe adapt: not before N group windows");
        p.windows = 128;
        check(bg::pipe_adapt_due(p), "pipe adapt: due after N group windows");
        p.last = 128;
        p.windows = 200;
        check(!bg::pipe_adapt_due(p), "pipe adapt: counted again from the last round");
        p.windows = 256;
        check(bg::pipe_adapt_due(p), "pipe adapt: due N windows after the last round");
        bg::PipeAdapt q = p;
        q.every = 0;
        check(!bg::pipe_adapt_due(q), "pipe adapt: never when off");
        q = p;
        q.tier_on = false;
        check(!bg::pipe_adapt_due(q), "pipe adapt: never with the adaptive tier off");
        q = p;
        q.async_tier = true;
        check(!bg::pipe_adapt_due(q), "pipe adapt: never beside --adapt-async 1");
        q = p;
        q.prompt_read = true;
        check(!bg::pipe_adapt_due(q), "pipe adapt: never while a prompt is read beside the slots");
        q = p;
        q.swaps_pending = true;
        check(!bg::pipe_adapt_due(q), "pipe adapt: never while the last round's copies are in flight");
    }

    // STRATA_PIPE_ADAPT_EVERY=auto
    check(bg::pipe_adapt_auto("auto") && !bg::pipe_adapt_auto("64") && !bg::pipe_adapt_auto(nullptr) && !bg::pipe_adapt_auto(""),
          "pipe adapt auto: only the word auto");
    check(bg::pipe_adapt_every("auto") == bg::kPipeAdaptStart, "pipe adapt auto: starts at its first interval");
    check(bg::pipe_adapt_next(128, 96, 96) == 64 && bg::pipe_adapt_next(128, 72, 96) == 64,
          "pipe adapt auto: a round that moved three quarters of its swaps halves the interval");
    check(bg::pipe_adapt_next(64, 24, 96) == 128 && bg::pipe_adapt_next(64, 0, 96) == 128,
          "pipe adapt auto: a round that moved a quarter or less doubles it");
    check(bg::pipe_adapt_next(64, 48, 96) == 64 && bg::pipe_adapt_next(64, 71, 96) == 64 && bg::pipe_adapt_next(64, 25, 96) == 64,
          "pipe adapt auto: in between it stays");
    check(bg::pipe_adapt_next(bg::kPipeAdaptMin, 96, 96) == bg::kPipeAdaptMin &&
          bg::pipe_adapt_next(bg::kPipeAdaptMax, 0, 96) == bg::kPipeAdaptMax, "pipe adapt auto: within its bounds");
    check(bg::pipe_adapt_next(0, 96, 96) == 0 && bg::pipe_adapt_next(32, 96, 0) == 32,
          "pipe adapt auto: nothing to adjust when the rounds or the swaps are off");

    // STRATA_SLOT_READ_WIDE / STRATA_SLOT_READ_AHEAD (#5866, #5868): off unless set, and only beside what they build on
    check(!bg::switch_on(nullptr) && !bg::switch_on("") && !bg::switch_on("0") && bg::switch_on("1") && bg::switch_on("2"),
          "slot read switches: unset, empty and 0 are off");
    check(!bg::slot_read_wide_on(nullptr, nullptr) && !bg::slot_read_wide_on("1", nullptr) && !bg::slot_read_wide_on(nullptr, "1") &&
          !bg::slot_read_wide_on("0", "1") && !bg::slot_read_wide_on("1", "0") && bg::slot_read_wide_on("1", "1"),
          "slot read wide: only with the slot read and its own switch");
    check(!bg::slot_read_ahead_on("1", "1", nullptr) && !bg::slot_read_ahead_on("1", nullptr, "1") && !bg::slot_read_ahead_on(nullptr, "1", "1") &&
          !bg::slot_read_ahead_on("1", "1", "0") && bg::slot_read_ahead_on("1", "1", "1"),
          "slot read ahead: only with the slot read, the wide read and its own switch");

    // STRATA_DF2_MAX_ACTIVE_SLOTS / STRATA_DF2_BATCH_AUTO (#8956): opt-in batch DFlash2 backoff
    check(bg::df2_max_active_slots(nullptr, nullptr, true) == 0 &&
          bg::df2_max_active_slots("", "", true) == 0 &&
          bg::df2_max_active_slots(nullptr, "0", true) == 0,
          "df2 backoff: unset defaults stay off");
    check(bg::df2_max_active_slots(nullptr, "1", true) == bg::kDf2AutoMaxActiveSlots,
          "df2 backoff: STRATA_DF2_BATCH_AUTO=1 defaults to 4 active slots on native GGUF");
    check(bg::df2_max_active_slots(nullptr, "1", false) == 0,
          "df2 backoff: STRATA_DF2_BATCH_AUTO=1 stays off on non-native packs unless explicit threshold set");
    check(bg::df2_max_active_slots("6", nullptr, false) == 6 &&
          bg::df2_max_active_slots("4", "1", true) == 4 &&
          bg::df2_max_active_slots("8", "1", true) == 8,
          "df2 backoff: explicit STRATA_DF2_MAX_ACTIVE_SLOTS sets threshold");
    check(bg::df2_max_active_slots("0", "1", true) == 0 &&
          bg::df2_max_active_slots("-2", "1", true) == 0,
          "df2 backoff: explicit <=0 disables STRATA_DF2_BATCH_AUTO=1");
    check(!bg::df2_batch_backoff(16, 0) && !bg::df2_batch_backoff(1, 4) && !bg::df2_batch_backoff(4, 4),
          "df2 backoff: active <= threshold or disabled keeps DFlash2 active");
    check(bg::df2_batch_backoff(5, 4) && bg::df2_batch_backoff(16, 4) && bg::df2_batch_backoff(32, 4),
          "df2 backoff: active > threshold engages backoff");
    {
        struct Drafter {
            int resets = 0;
            void reset() { ++resets; }
        } d;
        bool skipped = false;
        auto collect = [&](int active) {
            return bg::df2_collect_taps(bg::df2_batch_backoff(active, 4), skipped, d);
        };
        check(collect(2) && !skipped && d.resets == 0, "df2: ordinary windows keep the ring");
        check(!collect(5) && !collect(5) && skipped && d.resets == 0, "df2: high concurrency skips taps");
        check(collect(2) && !skipped && d.resets == 1, "df2: 5 to 2 resets stale taps before collecting fresh rows");
        check(collect(2) && d.resets == 1, "df2: subsequent windows retain fresh taps");
        skipped = true;   // admitted during backoff
        check(collect(4) && !skipped && d.resets == 2, "df2: skipped admission recovers at the threshold");
    }
    check(bg::df2_canonical_slot_order(true, false, true, 8, 8) &&
          bg::df2_canonical_slot_order(true, true, false, 4, 64) &&
          !bg::df2_canonical_slot_order(true, false, true, 16, 8) &&
          !bg::df2_canonical_slot_order(false, false, true, 4, 8),
          "df2 backoff: canonical ascending slot order when all active slots fit in one window");

    // STRATA_BATCH_MTP_CANONICAL_PACK=1 (opt-in, default off): native batch-MTP canonical slot packing
    check(bg::batch_start_slot(false, false, false, true, false, 4, 8, 1) == 1,
          "batch_mtp canonical pack default-off: keeps legacy next_slot rotation");
    check(bg::batch_start_slot(false, false, false, true, true, 4, 8, 1) == 0,
          "batch_mtp canonical pack (=1): 4 active slots (<= 8/2) starts at slot 0");
    check(bg::batch_start_slot(false, false, false, true, true, 2, 8, 3) == 0,
          "batch_mtp canonical pack (=1): tail 2 active slots (<= 8/2) starts at slot 0");
    check(bg::batch_start_slot(false, false, false, true, true, 8, 16, 5) == 0,
          "batch_mtp canonical pack (=1): wide16 8 active slots (<= 16/2) starts at slot 0");
    check(bg::batch_start_slot(false, false, false, true, true, 8, 8, 4) == 4,
          "batch_mtp canonical pack (=1): 8 active slots (> 8/2) keeps round-robin next_slot");
    check(bg::batch_start_slot(false, false, false, true, true, 1, 1, 2) == 2,
          "batch_mtp canonical pack (=1): win_cap 1 cannot fit 2-row slot");
    check(bg::batch_start_slot(false, false, false, true, true, INT_MAX, 8, 3) == 3,
          "batch_mtp canonical pack (=1): INT_MAX active slots does not overflow");
    check(bg::batch_start_slot(true, false, false, true, true, 4, 8, 2) == 2,
          "batch_df2 narrow no-backoff with batch_mtp=true: keeps next_slot (no mtp override)");
    check(bg::batch_start_slot(true, false, true, false, false, 8, 8, 2) == 0,
          "batch_df2 backoff canonical pack: preserved with mtp_canonical_pack=false");
    check(bg::batch_start_slot(true, true, false, true, false, 4, 16, 2) == 0,
          "wide DF2 canonical pack: unchanged with mtp_canonical_pack=false");
    check(bg::batch_start_slot(false, false, false, false, true, 4, 8, 2) == 2,
          "plain batch: keeps next_slot");
    check(bg::batch_start_slot(false, false, false, true, true, 0, 8, 2) == 2,
          "batch_mtp canonical pack (=1): zero active slots leaves next_slot");
    // Bucketed adaptive batch DFlash2 + fixed_graph prefix planner (Lever 3)
    {
        const auto off = bg::parse_df2_buckets(nullptr);
        const auto off0 = bg::parse_df2_buckets("0");
        const auto def = bg::parse_df2_buckets("1");
        const auto csv = bg::parse_df2_buckets("3,3,2,2,2,2,1,1");
        check(!off.enabled && !off0.enabled && def.enabled && csv.enabled,
              "df2 buckets: parse off / default / explicit CSV");
        check(bg::df2_bucket_extra(def, 2, 7, 7, 99, 64) == 3 &&
              bg::df2_bucket_extra(def, 4, 7, 7, 99, 64) == 2 &&
              bg::df2_bucket_extra(def, 6, 7, 7, 99, 64) == 2 &&
              bg::df2_bucket_extra(def, 8, 7, 7, 99, 64) == 0,
              "df2 buckets: default ladder picks uniform widths 3/2/2/0 for 2/4/6/8");
        check(bg::df2_bucket_extra(csv, 6, 7, 7, 99, 64) == 2 &&
              bg::df2_bucket_extra(csv, 8, 7, 7, 99, 64) == 1 &&
              csv.max_width == 3,
              "df2 buckets: explicit CSV overrides c=7..8 draft width");
        check(bg::df2_bucket_extra(csv, 8, 7, 7, 99, 16) == 1 &&
              bg::df2_bucket_extra(def, 4, 7, 7, 1, 64) == 1 &&
              bg::df2_bucket_extra(csv, 8, 7, 7, 99, 8) == 0,
              "df2 buckets: respects requested_cap and win_cap");
        check(bg::df2_prefix_bucket(1, 8, 2, 2) == 2 &&
              bg::df2_prefix_bucket(3, 8, 3, 2) == 4 &&
              bg::df2_prefix_bucket(3, 8, 4, 2) == 4 &&
              bg::df2_prefix_bucket(5, 8, 5, 2) == 6 &&
              bg::df2_prefix_bucket(5, 8, 6, 2) == 6 &&
              bg::df2_prefix_bucket(7, 8, 7, 2) == 8 &&
              bg::df2_prefix_bucket(7, 8, 8, 2) == 8 &&
              bg::df2_prefix_bucket(7, 8, 1, 2) == 0 &&
              bg::df2_prefix_bucket(5, 6, 4, 2) == 0 &&
              bg::df2_prefix_bucket(5, 6, 2, 2) == 0 &&
              bg::df2_prefix_bucket(2, 8, 2, 2) == 0,
              "df2 prefix bucket: pads <=1-slack prefixes to {2,4,6,8} and rejects >1-slot round-robin waste");
    }

    std::printf("%s\n", g_fail == 0 ? "batch_groups_test: all passed" : "batch_groups_test: FAILED");
    return g_fail == 0 ? 0 : 1;
}
