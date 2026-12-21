"""Static contract tests for STRATA_SHARED_KV_POOL lifecycle in engine/src/program/generate.cpp.

Guards against the PR #9141 exhaustion bugs (RTX 4090 48 GB) and all audit/review findings:
  1. IDLE_SLOT_EVICTION_MISSING: idle cached batch slots (!sl.active && sl.cached) must be
     evictable (best-effort park_slot + release_slot_shared_kv) under SharedKvArena pressure.
  2. MISSING_SLOT_TRUNCATE: every slot-finish / sl.cached=false invalidation site in generate.cpp
     (pmtp_nonfinite, pmtp_bdone, pump_nonfinite, pump_bdone, fixed_graph_pad, batch_groups_pad,
     nan_flush_idle, give_way_fail, admit_copy_fail) must release shared KV pages (either directly
     or via deferred post-commit release). Full-source audits fail loudly if any anchor vanishes.
  3. ASYNC_COMMIT_TRUNCATE_RACE / MISSING_DEFERRED_RELEASE:
     - batch_step must NOT truncate before commit_slot_prefixes_wait AND must drain pending
       releases AFTER commit_slot_prefixes_wait.
     - pmtp_verdict must NOT truncate immediately after async batch_commit_rows AND pmtp_settle
       must drain shared_kv_release_pending AFTER cudaStreamSynchronize.
  4. FATAL_EXIT_ON_ATOMIC_POOL_OOM: clean atomic shared_kv_pool page exhaustion on BOTH prefill
     (!sp_ok) and pipelined pump() (batch_launch / batch_launch_rows) must recover without
     exiting the engine process (return 1 / return false -> return 1).
  5. BORROW_DONOR_UNGUARDED_OR_STALE: borrow path must guard parked.serial across
     evict_idle_shared_kv and re-acquire donor via conversations.find(parked.serial) before restore.
  6. PIPED_SYNC_EVICT_DEADLOCK: evict_idle_shared_kv must gate cudaDeviceSynchronize on allow_sync,
     and pump() must drain busy stages before synchronous eviction (preventing doorbell deadlocks).
  7. PREFILL_STALE_COW_ESTIMATE: pre-flight prefill check must recalculate required pages AFTER
     evict_idle_shared_kv (evicting a co-owner drops refcount 2 -> 1 without changing free_pages).
  8. FIXED_PAD_BEFORE_VICTIM / VICTIM_MISSING_DEMAND: batch_step must fall back to unpadded
     execution before terminating an active victim, and shared_kv_pick_active_victim callers must
     supply per-slot demand (estimate_write_pages), exclusive pages, and deficit.
  9. Request ownership survives reader.join(); pending uploads drain before reuse.
 10. Both MTP paths accept one-row retries without reading a second residual.
 11. Only the blocked window provides victims. Compact rows keep their owners through the verdict.

Pass STRATA_CONTRACT_ROOT=<worktree> to audit another checkout or branch worktree.
"""

from __future__ import annotations

import os
import re
import unittest
from pathlib import Path

ROOT = Path(os.environ.get("STRATA_CONTRACT_ROOT") or Path(__file__).resolve().parent.parent)
GENERATE_CPP = ROOT / "engine" / "src" / "program" / "generate.cpp"


def _find_line_windows(src: str, pattern: str, before: int = 2, after: int = 12) -> list[tuple[int, str]]:
    lines = src.splitlines()
    hits: list[tuple[int, str]] = []
    rx = re.compile(pattern)
    for idx, line in enumerate(lines):
        if rx.search(line):
            lo = max(0, idx - before)
            hi = min(len(lines), idx + after + 1)
            hits.append((idx + 1, "\n".join(lines[lo:hi])))
    return hits


def _has_truncate_or_helper(snippet: str) -> bool:
    return bool(
        re.search(r"\bshared_kv_truncate\s*\(", snippet)
        or re.search(r"\bshared_kv_release_from\s*\(", snippet)
        or re.search(r"\brelease_slot_shared_kv\s*\(", snippet)
        or re.search(r"\bevict_cached_slot_shared_kv\s*\(", snippet)
    )


def _has_release_or_deferred(snippet: str) -> bool:
    return _has_truncate_or_helper(snippet) or bool(
        re.search(r"\bshared_kv_release_pending\s*=\s*true\b", snippet)
        or re.search(r"\bshared_kv_pending_release\.push_back\s*\(", snippet)
    )


# The batch packing loop's "no draft rows" branch in its 0.2.34 if-chain form (the 0.2.33 form was `const int extra = skv_no_drafts ? 0`).
EXTRA_NO_DRAFTS_0234 = "if (skv_no_drafts) {\n                    extra = 0;"


def audit_shared_kv_pool_sources(generate_src: str, *, require_all_sites: bool = False) -> list[str]:
    """Return a list of contract violation IDs (empty means PASS or feature absent)."""
    if "STRATA_SHARED_KV_POOL" not in generate_src:
        return []

    errors: list[str] = []
    lines = generate_src.splitlines()

    # 1. Idle cached-slot LRU eviction helper under pool pressure: must park_slot + truncate idle cached slots.
    has_idle_evict = bool(
        re.search(
            r"park_slot\s*\([^)]*\).*?(?:shared_kv_truncate|shared_kv_release_from|release_slot_shared_kv)",
            generate_src,
            re.DOTALL,
        )
        and re.search(
            r"(?:evict|reclaim)[A-Za-z0-9_]*shared_kv|shared_kv[A-Za-z0-9_]*(?:evict|reclaim|ensure|reserve)",
            generate_src,
            re.IGNORECASE,
        )
    )
    if not has_idle_evict:
        errors.append("IDLE_SLOT_EVICTION_MISSING")

    # 2. Every slot-finish / sl.cached=false invalidation site must release shared KV pages (directly or deferred).
    #    Patterns match BOTH braced `{ ... }` and unbraced forms so mutations cannot silently evade the anchor.
    #    Tuple: (name, pattern, before_lines, after_lines, allow_deferred)
    site_checks: list[tuple[str, str, int, int, bool]] = [
        (
            "pmtp_nonfinite",
            r'BDONE %d %lld nonfinite %.1f\\n", b,[^\n]*\n\s*sl\.active = false;\s*\n\s*sl\.fly = 0;',
            0,
            10,
            True,
        ),
        (
            "pmtp_bdone",
            r'BDONE %d %lld %s %.1f%s%s\\n", blk\.b,[^\n]*\n\s*sl\.active = false;',
            0,
            12,
            True,
        ),
        (
            "pump_nonfinite",
            r'BDONE %d %lld nonfinite %.1f\\n", b,[^\n]*\n\s*sl\.active = false;\s*\n\s*sl\.cached = false;\s*\n\s*sl\.checks\.clear\(\);',
            0,
            10,
            False,
        ),
        ("pump_bdone", r"prepare_finished_pad\(b\);", 0, 3, False),
        (
            "fixed_graph_pad",
            r"if \(bs\[b\]\.cached\)\s*\{\s*park_slot\(\(int\) b\);\s*bs\[b\]\.cached = false;",
            0,
            3,
            False,
        ),
        (
            "batch_groups_pad",
            r"if \(!sl\.active\)\s*(?:\{[^}\n]*sl\.cached = false;[^}\n]*\}|sl\.cached = false;)\s*// its pad row writes its state",
            0,
            1,
            False,
        ),
        (
            "nan_flush_idle",
            r"\} else if \(sl\.cached\) \{\s*\n\s*sl\.cached = false;\s*\n\s*sl\.partial = false;",
            0,
            10,
            False,
        ),
        (
            "give_way_fail",
            r"if \(can\)\s*(?:\{[^}\n]*bs\[\(size_t\) ys\]\.cached = false;[^}\n]*\}|bs\[\(size_t\) ys\]\.cached = false;)\s*// half written",
            0,
            1,
            False,
        ),
        (
            "admit_copy_fail",
            r"bs\[\(size_t\) admit_slot\]\.cached = false;\s*// its sessions may be half written",
            0,
            3,
            False,
        ),
    ]
    for site_name, pat, before, after, allow_deferred in site_checks:
        # The non-pipelined finish loop emits the same protocol lines; it defers its own releases.
        start = generate_src.find("auto finish_group =") if site_name.startswith("pump_") else 0
        m = re.compile(pat, re.DOTALL).search(generate_src, max(0, start))
        if not m:
            if require_all_sites:
                errors.append(f"ANCHOR_NOT_FOUND:{site_name}")
            continue
        start_line = generate_src[: m.start()].count("\n")
        lo = max(0, start_line - before)
        hi = min(len(lines), start_line + m.group(0).count("\n") + after + 1)
        window = "\n".join(lines[lo:hi])
        ok = _has_release_or_deferred(window) if allow_deferred else _has_truncate_or_helper(window)
        if not ok:
            errors.append(f"MISSING_SLOT_TRUNCATE:{site_name}")

    # 3A. Async-commit UAF guard + mandatory deferred post-commit drain in batch_step.
    m_async = re.search(r"commit_slot_prefixes_async\s*\(", generate_src)
    # the batch window's BDONE line carries the read time as a second text field (read=), as the pump's line has since
    # the slot read (#5864): the anchor takes the extra field with it
    m_bdone = re.search(r'std::printf\("BDONE %d %lld %s %.1f%s(?:%s)?\\n", b,', generate_src)
    if m_async and m_bdone and m_async.start() < m_bdone.start():
        search_from = m_async.start()
        m_guard = re.search(r"\}\s*[A-Za-z0-9_]*commit_guard\s*\{[^}]*\};", generate_src[search_from : m_bdone.start()])
        if m_guard:
            search_from += m_guard.end()
        tail_after_bdone = generate_src[m_bdone.end() : m_bdone.end() + 700]
        m_break = re.search(r"\bbreak\s*;\s*\n\s*\}", tail_after_bdone)
        end_pos = m_bdone.end() + (m_break.end() if m_break else min(len(tail_after_bdone), 350))
        between = generate_src[search_from:end_pos]
        trunc_in_loop = re.search(r"\b(?:shared_kv_truncate|release_slot_shared_kv)\s*\(", between)
        waits_before_trunc = bool(
            trunc_in_loop
            and re.search(
                r"\b(?:commit_slot_prefixes_wait|commit_guard\.wait|wait_commit)\s*\(",
                between[: trunc_in_loop.start()],
            )
        )
        if trunc_in_loop and not waits_before_trunc:
            errors.append("ASYNC_COMMIT_TRUNCATE_RACE")
        # Also verify deferred release is actually drained AFTER commit_slot_prefixes_wait!
        m_wait = re.search(r"ver\.commit_slot_prefixes_wait\s*\(\s*err\s*\)", generate_src[end_pos : end_pos + 24000])   # 0.2.34: the kquants-parallel window code (bucket graphs, DFlash2 leases) sits between BDONE and the wait
        if m_wait:
            after_wait = generate_src[end_pos + m_wait.end() : end_pos + m_wait.end() + 600]
            if not (
                re.search(r"\bshared_kv_pending_release\b", after_wait)
                and _has_truncate_or_helper(after_wait)
            ):
                errors.append("MISSING_DEFERRED_RELEASE:batch_step")
        elif require_all_sites:
            errors.append("ANCHOR_NOT_FOUND:batch_step_commit_wait")
    elif require_all_sites:
        errors.append("ANCHOR_NOT_FOUND:batch_step_async_commit")

    # 3B. Async-commit UAF guard + deferred release drain in pmtp_verdict -> pmtp_settle.
    m_pmtp_commit = re.search(r"stage_verifier\(k\)\.batch_commit_rows\s*\(G\.rows,\s*G\.S,\s*G\.hbase,\s*keep\.data\(\)", generate_src)
    m_pmtp_settle = re.search(r"auto pmtp_settle\s*=\s*\[&\]\s*\(\)\s*->\s*bool\s*\{", generate_src)
    if m_pmtp_commit and m_pmtp_settle and m_pmtp_commit.start() < m_pmtp_settle.start():
        pmtp_body = generate_src[m_pmtp_commit.end() : m_pmtp_settle.start()]
        if _has_truncate_or_helper(pmtp_body):
            errors.append("ASYNC_COMMIT_TRUNCATE_RACE:pmtp")
        settle_body = generate_src[m_pmtp_settle.start() : m_pmtp_settle.start() + 1400]
        m_sync = re.search(r"cudaStreamSynchronize\s*\(\s*vk\.stream\(\)\s*\)", settle_body)
        if not (
            m_sync
            and re.search(r"\bshared_kv_release_pending\b", settle_body[m_sync.end() :])
            and _has_truncate_or_helper(settle_body[m_sync.end() :])
        ):
            errors.append("MISSING_DEFERRED_RELEASE:pmtp_settle")
    elif require_all_sites:
        errors.append("ANCHOR_NOT_FOUND:pmtp_settle")

    # 4A. Atomic shared_kv_pool page exhaustion on the prompt-read (!sp_ok) path must not hard-exit (return 1).
    sp_fail_hits = _find_line_windows(generate_src, r"if \(!sp_ok\) \{", before=0, after=24)
    if sp_fail_hits:
        _, sp_block = sp_fail_hits[0]
        handles_shared_kv_per_req = bool(
            "shared_kv_pool" in sp_block
            or "shared_kv_oom" in sp_block
            or "shared_kv_is_pool_oom_error" in sp_block
            or "out of physical pages" in sp_block
        )
        if "return 1;" in sp_block and not handles_shared_kv_per_req:
            errors.append("FATAL_EXIT_ON_ATOMIC_POOL_OOM:prefill")
    elif require_all_sites:
        errors.append("ANCHOR_NOT_FOUND:sp_ok")

    # 4B. Atomic shared_kv_pool page exhaustion in pipelined pump() (batch_launch / batch_launch_rows)
    #     must recover cleanly without returning false (-> return 1).
    m_pipe_launch = re.search(r"stage_verifier\(k\)\.batch_launch_rows\s*\(", generate_src)
    if m_pipe_launch:
        launch_block = generate_src[m_pipe_launch.start():].partition("stage_in_flight.launch(")[0]
        if not (
            re.search(r"\bshared_kv_is_pool_oom_error\s*\(\s*err\s*\)", launch_block)
            and re.search(r"\bcontinue\s*;", launch_block)
        ):
            errors.append("FATAL_EXIT_ON_ATOMIC_POOL_OOM:pump")
    elif require_all_sites:
        errors.append("ANCHOR_NOT_FOUND:pump_batch_launch")

    # 5. Borrow path must guard parked.serial across evict_idle_shared_kv AND re-acquire donor before restore.
    m_borrow = re.search(r"if \(borrow\) \{\s*\n\s*const auto t0 = Clock::now\(\);", generate_src)
    if m_borrow:
        borrow_block = generate_src[m_borrow.start() : m_borrow.start() + 3600]
        m_ev = re.search(r"\bevict_idle_shared_kv\s*\(", borrow_block)
        m_rest = re.search(r"conversation_snapshot_restore_prefix\s*\(\s*\*donor", borrow_block)
        if m_ev and m_rest and m_ev.start() < m_rest.start():
            before_ev = borrow_block[: m_ev.start()]
            between_ev_rest = borrow_block[m_ev.end() : m_rest.start()]
            has_guard = bool(
                re.search(r"\b(?:conversations|cache)\.guard\s*\(", before_ev)
                and re.search(r"\bparked\.serial\b", before_ev)
            )
            has_reacquire = bool(re.search(r"\bdonor\s*=\s*conversations\.find\s*\(\s*parked\.serial\s*\)", between_ev_rest))
            if not has_guard:
                errors.append("BORROW_DONOR_UNGUARDED")
            if not has_reacquire:
                errors.append("BORROW_DONOR_STALE_POINTER")
        elif require_all_sites:
            errors.append("ANCHOR_NOT_FOUND:borrow_evict_restore")
    elif require_all_sites:
        errors.append("ANCHOR_NOT_FOUND:borrow")

    # 6. Pipelined eviction deadlock guard:
    #    - evict_idle_shared_kv must gate cudaDeviceSynchronize() on allow_sync/do_sync.
    #    - pump() must not invoke synchronous evict_idle_shared_kv directly before batch_launch while stages can be busy.
    m_ev_def = re.search(r"auto evict_idle_shared_kv\s*=\s*\[&\]\s*\(", generate_src)
    if m_ev_def:
        ev_body = generate_src[m_ev_def.start() : m_ev_def.start() + 3000]
        if not (
            re.search(r"\ballow_sync\b", ev_body)
            and re.search(r"if\s*\([^\n]*do_sync[^\n]*\)\s*\{[\s\S]{0,260}?cudaDeviceSynchronize\s*\(", ev_body)
        ):
            errors.append("EVICT_UNCONDITIONAL_DEVICE_SYNC")
    elif require_all_sites:
        errors.append("ANCHOR_NOT_FOUND:evict_idle_shared_kv")

    if m_pipe_launch:
        pre_launch = generate_src[max(0, m_pipe_launch.start() - 500) : m_pipe_launch.start()]
        if re.search(r"\bevict_idle_shared_kv\s*\(", pre_launch):
            errors.append("PIPED_SYNC_EVICT_DEADLOCK")
    m_pipe_rec = re.search(r"auto pipe_skv_recover\s*=\s*\[&\]", generate_src)
    if m_pipe_rec:
        rec_body = generate_src[m_pipe_rec.start() : m_pipe_rec.start() + 1800]
        if not re.search(r"if\s*\(\s*pipe_stages_busy\s*\(\s*\)\s*\)\s*return\s+true\s*;", rec_body):
            errors.append("PIPED_SYNC_EVICT_DEADLOCK")
    elif require_all_sites:
        errors.append("ANCHOR_NOT_FOUND:pipe_skv_recover")

    # 7. Prefill pre-flight must recalculate required pages AFTER evict_idle_shared_kv (stale CoW estimate guard).
    m_pre = re.search(r"const int64_t pre_pos0 = reread_to > 0 \? 0 : resume;", generate_src)
    if m_pre:
        pre_block = generate_src[m_pre.start() : m_pre.start() + 1400]
        m_pre_ev = re.search(r"\bevict_idle_shared_kv\s*\(", pre_block)
        m_pre_err = re.search(r'std::printf\("ERR %s\\n"', pre_block)
        if m_pre_ev and m_pre_err and m_pre_ev.start() < m_pre_err.start():
            between = pre_block[m_pre_ev.end() : m_pre_err.start()]
            if not re.search(r"\b(?:shared_kv_main_fits|shared_kv_estimate_write_pages)\s*\(", between):
                errors.append("PREFILL_STALE_COW_ESTIMATE")
        elif require_all_sites:
            errors.append("ANCHOR_NOT_FOUND:prefill_evict_err")
    elif require_all_sites:
        errors.append("ANCHOR_NOT_FOUND:prefill_preflight")

    # 8. batch_step unpadded fallback before victim drop + demand-aware active victim selection.
    before_pick = ""
    m_bdrop = re.search(r"auto batch_evict_or_drop_victim\s*=\s*\[&\]", generate_src)
    if m_bdrop:
        bdrop_body = generate_src[m_bdrop.start() : m_bdrop.start() + 6500]
        m_vpick = re.search(r"shared_kv_pick_active_victim\s*\(", bdrop_body)
        if m_vpick:
            before_pick = bdrop_body[: m_vpick.start()]
            if not re.search(r"if\s*\(\s*fixed\s*&&\s*allow_fixed\s*\)\s*\{[^}]*allow_fixed\s*=\s*false\s*;", before_pick, re.DOTALL):
                errors.append("FIXED_PAD_BEFORE_VICTIM")
            if not (
                re.search(r"\bshared_kv_exclusive_pages\s*\(", before_pick)
                and re.search(r"\bshared_kv_estimate_write_pages\s*\(", before_pick)
                and re.search(r"shared_kv_pick_active_victim\s*\(\s*acands\s*,", bdrop_body[m_vpick.start() : m_vpick.start() + 100])
            ):
                errors.append("VICTIM_MISSING_DEMAND")
        elif require_all_sites:
            errors.append("ANCHOR_NOT_FOUND:batch_step_victim_pick")
    elif require_all_sites:
        errors.append("ANCHOR_NOT_FOUND:batch_evict_or_drop_victim")

    # 9. Joining the reader permits synchronization, not eviction of the request's main session.
    if require_all_sites:
        if not (re.search(r"SharedKvMainUse\s+\w+\(main_ss_in_use\);", generate_src)
                and re.search(r"if \(allow_evict_main && !main_ss_in_use && do_sync", generate_src)):
            errors.append("MAIN_SESSION_NOT_PROTECTED")
        if not (re.search(r"in_conc_prompt_read = true;\s*sp\.stop_at_chunk =", generate_src)
                and re.search(r"reader\.join\(\);[^\n]*\n\s*in_conc_prompt_read = false;\s*"
                              r"sp\.stop_at_chunk = nullptr;\s*if \(!pump_ok \|\| !pipe_drain\(\)\)", generate_src)
                and "const bool can_sync = !in_conc_prompt_read;" in generate_src):
            errors.append("PIPE_READER_LIFETIME")
        if not ("while (pipe_inflight() || pipe_skv_drain)" in generate_src
                and "if (pipe_skv_uploads) return true;" in generate_src
                and "if (pipe_skv_uploads && !pmtp)" in generate_src):
            errors.append("PIPE_UPLOAD_LIFETIME")

    # 10. Both MTP copy paths must use the actual packed row count, even when fusion declines.
    if require_all_sites:
        # 0.2.34: the batch packing loop decides a slot's draft rows in an if-chain (kquants-parallel); the first branch is still "no drafts"
        if not (("const int extra = skv_no_drafts ? 0" in generate_src or EXTRA_NO_DRAFTS_0234 in generate_src)
                and "batch_mtp && !skv_no_drafts &&" in before_pick
                and "shared_kv_retry_without_drafts(S, A, deficit_before, force_victim)" in before_pick):
            errors.append("MTP_MISSING_BARE_RETRY")
        for width, start in (("nrow[t]", "first[t]"), ("pm.nrow", "pm.first")):
            if not (f"{width} * stride * sizeof(float), cudaMemcpyDeviceToDevice" in generate_src
                    and f"->draft({width}, outb + {start}," in generate_src
                    and "pending_mtp.push_back({b, first[t], keep[b], nrow[t]})" in generate_src):
                errors.append("MTP_WRONG_ROW_COUNT")
                break

    # 11. Keep the owner of the overflow, and preserve that mapping through launch and verdict.
    if require_all_sites:
        if not (generate_src.count("pipe_skv_blocked = pick;") == 2
                and "shared_kv_pick_window_victim(" in generate_src
                and "pg[(size_t) pipe_skv_blocked]" in generate_src):
            errors.append("PIPE_VICTIM_SCOPE")
        if not (generate_src.count("G.compact = true;") == 2
                and ".batch_launch_selected(G.rows, G.S, G.hbase," in generate_src
                and "const int b = G.rows[t];" in generate_src.partition("auto finish_group =")[2].partition("if (deferred ?")[0]
                and "batch_repack_rows(" in generate_src):
            errors.append("PIPE_ROW_MAPPING")
        if not ("shared_kv_trim_proposals(" in generate_src
                and "pipe_trim_optional(G);" in generate_src
                and "pipe_group_need_on_stage(G, s) - binding->arena->free_pages()" in generate_src):
            errors.append("PIPE_DRAFT_PAGES_RETAINED")

    return errors


class TestSharedKvPoolContract(unittest.TestCase):
    def test_repo_sources_satisfy_contract(self) -> None:
        if not GENERATE_CPP.exists():
            self.skipTest(f"{GENERATE_CPP} not found")
        src = GENERATE_CPP.read_text(encoding="utf-8", errors="replace")
        if "STRATA_SHARED_KV_POOL" not in src:
            self.assertEqual(audit_shared_kv_pool_sources(src, require_all_sites=False), [])
            return
        self.assertEqual(audit_shared_kv_pool_sources(src, require_all_sites=True), [])

    def test_absent_feature_passes_cleanly(self) -> None:
        self.assertEqual(audit_shared_kv_pool_sources("int main() { return 0; }\n"), [])

    def test_catches_synthetic_regressions(self) -> None:
        buggy = r'''
        // STRATA_SHARED_KV_POOL
        if (async_commit_active ? ver.commit_slot_prefixes_async(keep.data(), err) : ver.commit_slots(err)) {}
        if (fin != nullptr) {
            std::printf("BDONE %d %lld %s %.1f%s\n", b, (long long) sl.produced, fin, ms, "");
            sl.active = false;
            sl.cached = o.prompt_cache > 0;
            if (!sl.cached) shared_kv_truncate(*bslot_ss[0][b], 0, nullptr);
        }
        if (bs[b].cached) { park_slot((int) b); bs[b].cached = false; }
        if (!sl.active) sl.cached = false;   // its pad row writes its state
        if (can) bs[(size_t) ys].cached = false;   // half written
        } else if (sl.cached) {
            sl.cached = false;
            sl.partial = false;
            sl.checks.clear();
        }
        if (!sp_ok) {
            if (yielded_at < 0 && (batch_fatal || !stop_req.load())) {
                std::printf("ERR %s\n", err.c_str());
                if (cudaPeekAtLastError() != cudaSuccess) std::_Exit(1);
                return 1;
            }
        }
        '''
        errs = set(audit_shared_kv_pool_sources(buggy))
        self.assertIn("IDLE_SLOT_EVICTION_MISSING", errs)
        self.assertIn("MISSING_SLOT_TRUNCATE:fixed_graph_pad", errs)
        self.assertIn("MISSING_SLOT_TRUNCATE:batch_groups_pad", errs)
        self.assertIn("MISSING_SLOT_TRUNCATE:give_way_fail", errs)
        self.assertIn("MISSING_SLOT_TRUNCATE:nan_flush_idle", errs)
        self.assertIn("ASYNC_COMMIT_TRUNCATE_RACE", errs)
        self.assertIn("FATAL_EXIT_ON_ATOMIC_POOL_OOM:prefill", errs)

    def test_mutations_on_repo_sources_are_detected(self) -> None:
        """Mutation test: removing each critical safeguard from generate.cpp MUST fail the verifier."""
        if not GENERATE_CPP.exists():
            self.skipTest(f"{GENERATE_CPP} not found")
        src = GENERATE_CPP.read_text(encoding="utf-8", errors="replace")
        if "STRATA_SHARED_KV_POOL" not in src:
            self.skipTest("STRATA_SHARED_KV_POOL not present in this checkout")

        mutations: list[tuple[str, str, str, str]] = [
            ("leak_draft_page", "pipe_trim_optional(G);", "", "PIPE_DRAFT_PAGES_RETAINED"),
            ("omit_pending_drain", "while (pipe_inflight() || pipe_skv_drain)", "while (pipe_inflight())",
             "PIPE_UPLOAD_LIFETIME"),
            ("omit_compaction", "G.compact = true;", "G.compact = false;", "PIPE_ROW_MAPPING"),
            ("lose_verdict_owner", "const int b = G.rows[t];\n                    BSlot& sl = bs[(size_t) b];\n                    if (!sl.active) continue;",
             "const int b = gi * GS + t;", "PIPE_ROW_MAPPING"),
            ("remove_pump_finish_release", "if (!sl.cached) release_slot_shared_kv(b);", "",
             "MISSING_SLOT_TRUNCATE:pump_bdone"),
            ("forget_group", "pipe_skv_blocked = pick;", "pipe_skv_blocked = -1;", "PIPE_VICTIM_SCOPE"),
            ("global_victim", "shared_kv_pick_window_victim(", "shared_kv_pick_active_victim(", "PIPE_VICTIM_SCOPE"),
            ("skip_selected_launch", ".batch_launch_selected(G.rows,", ".batch_launch(", "PIPE_ROW_MAPPING"),
            ("drop_repack", "batch_repack_rows(", "no_repack(", "PIPE_ROW_MAPPING"),
            ("omit_mtp_fallback", "batch_mtp && !skv_no_drafts &&", "batch_df2 && !skv_no_drafts &&",
             "MTP_MISSING_BARE_RETRY"),
            ("force_proposal", EXTRA_NO_DRAFTS_0234, EXTRA_NO_DRAFTS_0234.replace("if (skv_no_drafts)", "if (false)"),
             "MTP_MISSING_BARE_RETRY"),
            ("wide_copy", "nrow[t] * stride * sizeof(float)", "2 * stride * sizeof(float)", "MTP_WRONG_ROW_COUNT"),
            ("wide_draft", "->draft(nrow[t], outb", "->draft(2, outb", "MTP_WRONG_ROW_COUNT"),
            ("wide_pending_copy", "pm.nrow * stride * sizeof(float)", "2 * stride * sizeof(float)", "MTP_WRONG_ROW_COUNT"),
            ("wide_pending_draft", "->draft(pm.nrow, outb", "->draft(2, outb", "MTP_WRONG_ROW_COUNT"),
            ("unprotect_main", "allow_evict_main && !main_ss_in_use && do_sync", "allow_evict_main && do_sync",
             "MAIN_SESSION_NOT_PROTECTED"),
            ("omit_request_scope", "SharedKvMainUse request_main(main_ss_in_use);", "", "MAIN_SESSION_NOT_PROTECTED"),
            ("join_loses_ownership", "in_conc_prompt_read = false;\n                        sp.stop_at_chunk = nullptr;",
             "in_prompt_read = false;\n                        sp.stop_at_chunk = nullptr;", "PIPE_READER_LIFETIME"),
            (
                "remove_batch_groups_pad_release",
                "if (!sl.active) { sl.cached = false; release_slot_shared_kv(pick * GS + t); }   // its pad row writes its state",
                "if (!sl.active) { sl.cached = false; }   // its pad row writes its state",
                "MISSING_SLOT_TRUNCATE:batch_groups_pad",
            ),
            (
                "remove_give_way_fail_release",
                "if (can) { bs[(size_t) ys].cached = false; release_slot_shared_kv(ys); }   // half written",
                "if (can) { bs[(size_t) ys].cached = false; }   // half written",
                "MISSING_SLOT_TRUNCATE:give_way_fail",
            ),
            (
                "remove_fixed_graph_pad_release",
                "if (bs[b].cached) { park_slot((int) b); bs[b].cached = false; release_slot_shared_kv((int) b); }",
                "if (bs[b].cached) { park_slot((int) b); bs[b].cached = false; }",
                "MISSING_SLOT_TRUNCATE:fixed_graph_pad",
            ),
            (
                "remove_admit_copy_fail_release",
                "bs[(size_t) admit_slot].cached = false;   // its sessions may be half written\n                    release_slot_shared_kv(admit_slot);",
                "bs[(size_t) admit_slot].cached = false;   // its sessions may be half written",
                "MISSING_SLOT_TRUNCATE:admit_copy_fail",
            ),
            (
                "remove_batch_step_deferred_drain",
                "for (const int b_rel : shared_kv_pending_release) release_slot_shared_kv(b_rel);",
                "// removed deferred post-commit release",
                "MISSING_DEFERRED_RELEASE:batch_step",
            ),
            (
                "remove_pmtp_settle_deferred_drain",
                "if (bs[(size_t) b].shared_kv_release_pending) {\n                    bs[(size_t) b].shared_kv_release_pending = false;\n                    release_slot_shared_kv(b);\n                }",
                "// removed pmtp settle drain",
                "MISSING_DEFERRED_RELEASE:pmtp_settle",
            ),
            (
                "remove_borrow_donor_guard",
                "BorrowDonorGuard(strata::core::ConversationCache& c, uint64_t serial) : cache(c) {\n                            cache.guard(serial);",
                "BorrowDonorGuard(strata::core::ConversationCache& c, uint64_t serial) : cache(c) {\n                            // removed donor guard",
                "BORROW_DONOR_UNGUARDED",
            ),
            (
                "remove_borrow_donor_reacquire",
                "\n                    donor = conversations.find(parked.serial);",
                "\n                    // removed donor reacquire",
                "BORROW_DONOR_STALE_POINTER",
            ),
            (
                "remove_pump_oom_recovery",
                "if (strata::core::shared_kv_is_pool_oom_error(err) && cudaPeekAtLastError() == cudaSuccess) {\n                        // Atomic shared_kv_pool OOM before cudaGraphLaunch:",
                "if (false) {\n                        // removed pump OOM check:",
                "FATAL_EXIT_ON_ATOMIC_POOL_OOM:pump",
            ),
            (
                "remove_evict_do_sync_gate",
                "if (!order.empty() && do_sync) {",
                "if (!order.empty()) {",
                "EVICT_UNCONDITIONAL_DEVICE_SYNC",
            ),
            (
                "remove_pipe_busy_guard",
                "if (pipe_stages_busy()) return true;   // Never synchronize while any stage graph is running",
                "// removed busy guard",
                "PIPED_SYNC_EVICT_DEADLOCK",
            ),
            (
                "remove_prefill_post_evict_recalc",
                "if (!shared_kv_main_fits(pre_pos0, pre_n, need_after)) {",
                "if (shared_kv_min_free_pages() < need_before) {",
                "PREFILL_STALE_COW_ESTIMATE",
            ),
            (
                "remove_batch_unpadded_fallback",
                "if (fixed && allow_fixed) {\n                    allow_fixed = false;\n                    return true;\n                }",
                "// removed unpadded fallback",
                "FIXED_PAD_BEFORE_VICTIM",
            ),
        ]

        for label, old, new, expected_err in mutations:
            with self.subTest(mutation=label):
                self.assertIn(old, src, f"mutation target missing from generate.cpp: {label}")
                mutated = src.replace(old, new, 1)
                errs = audit_shared_kv_pool_sources(mutated, require_all_sites=True)
                self.assertIn(expected_err, errs, f"mutation {label} was not caught! got: {errs}")


if __name__ == "__main__":
    unittest.main()
