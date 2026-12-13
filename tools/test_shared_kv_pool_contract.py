"""Static contract tests for STRATA_SHARED_KV_POOL lifecycle in engine/src/program/generate.cpp.

Guards against four regressions reported on PR #9141 (RTX 4090 sm_89 shared_kv_pool exhaustion)
and verified during the lifecycle audit:
  1. IDLE_SLOT_EVICTION_MISSING: idle cached batch slots (!sl.active && sl.cached) must be
     evictable (best-effort park_slot + shared_kv_truncate(..., 0)) under SharedKvArena pressure
     so finished slots never starve incoming prompts or restores.
  2. MISSING_SLOT_TRUNCATE: every slot-finish / sl.cached=false invalidation site in generate.cpp
     (batch_step, pmtp_verdict, pump, fixed_graph idle pad, batch_groups pad, #879 nan_flush,
     and failed copy_to_slot) must release shared KV pages (shared_kv_truncate or a unified
     slot-release helper) so pages cannot leak across turns.
  3. ASYNC_COMMIT_TRUNCATE_RACE: batch_step must not call shared_kv_truncate on a slot while
     commit_slot_prefixes_async is still in flight (prevents concurrent prefill UAF on the GPU).
  4. FATAL_EXIT_ON_ATOMIC_POOL_OOM: clean atomic shared_kv_pool page exhaustion on the GEN/BGEN
     prefill path (cudaPeekAtLastError() == cudaSuccess) must fail per-request instead of
     exiting the engine process (return 1), which trips server.py's CRASH_LOOP_MAX=3 503 breaker.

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


def audit_shared_kv_pool_sources(generate_src: str) -> list[str]:
    """Return a list of contract violation IDs (empty means PASS or feature absent)."""
    if "STRATA_SHARED_KV_POOL" not in generate_src:
        return []

    errors: list[str] = []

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

    # 2. Every slot-finish / sl.cached=false invalidation site must release shared KV pages.
    #    Check each named site family present in generate.cpp.
    site_checks: list[tuple[str, str, int, int]] = [
        ("pmtp_nonfinite", r'BDONE %d %lld nonfinite %.1f\\n", b,[^\n]*\n\s*sl\.active = false;\s*\n\s*sl\.fly = 0;', 0, 10),
        ("pmtp_bdone", r'BDONE %d %lld %s %.1f%s%s\\n", blk\.b,[^\n]*\n\s*sl\.active = false;', 0, 12),
        ("pump_nonfinite", r'BDONE %d %lld nonfinite %.1f\\n", gi \* GS \+ t,[^\n]*\n\s*sl\.active = false;', 0, 10),
        ("pump_bdone", r"prepare_finished_pad\(gi \* GS \+ t\);", 10, 6),
        ("fixed_graph_pad", r"if \(bs\[b\]\.cached\) \{ park_slot\(\(int\) b\); bs\[b\]\.cached = false;", 0, 6),
        ("batch_groups_pad", r"if \(!sl\.active\) sl\.cached = false;\s*// its pad row writes its state", 0, 6),
        ("nan_flush_idle", r"\} else if \(sl\.cached\) \{\s*\n\s*sl\.cached = false;\s*\n\s*sl\.partial = false;", 0, 10),
        ("give_way_fail", r"if \(can\) bs\[\(size_t\) ys\]\.cached = false;\s*// half written", 0, 5),
        ("admit_copy_fail", r"bs\[\(size_t\) admit_slot\]\.cached = false;\s*// its sessions may be half written", 0, 5),
    ]
    for site_name, pat, before, after in site_checks:
        rx = re.compile(pat, re.DOTALL)
        m = rx.search(generate_src)
        if not m:
            continue
        start_line = generate_src[: m.start()].count("\n")
        lines = generate_src.splitlines()
        lo = max(0, start_line - before)
        hi = min(len(lines), start_line + m.group(0).count("\n") + after + 1)
        window = "\n".join(lines[lo:hi])
        if not _has_truncate_or_helper(window):
            errors.append(f"MISSING_SLOT_TRUNCATE:{site_name}")

    # 3. Async-commit UAF guard in batch_step: shared_kv_truncate must not run while async commit is pending.
    m_async = re.search(r"commit_slot_prefixes_async\s*\(", generate_src)
    m_bdone = re.search(r'std::printf\("BDONE %d %lld %s %.1f%s\\n", b,', generate_src)
    if m_async and m_bdone and m_async.start() < m_bdone.start():
        # Skip past BatchCommitGuard's own destructor definition so its deferred wait doesn't look like an eager wait.
        search_from = m_async.start()
        m_guard = re.search(r"\}\s*[A-Za-z0-9_]*commit_guard\s*\{[^}]*\};", generate_src[search_from : m_bdone.start()])
        if m_guard:
            search_from += m_guard.end()
        # Scope to the end of the BDONE `if (fin != nullptr)` block (up to `break;` + closing brace).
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

    # 4. Atomic shared_kv_pool page exhaustion on the prompt-read (!sp_ok) path must not hard-exit (return 1).
    sp_fail_hits = _find_line_windows(
        generate_src,
        r"if \(!sp_ok\) \{",
        before=0,
        after=24,
    )
    if sp_fail_hits:
        _, sp_block = sp_fail_hits[0]
        handles_shared_kv_per_req = bool(
            "shared_kv_pool" in sp_block
            or "shared_kv_oom" in sp_block
            or "out of physical pages" in sp_block
        )
        if "return 1;" in sp_block and not handles_shared_kv_per_req:
            errors.append("FATAL_EXIT_ON_ATOMIC_POOL_OOM:prefill")

    return errors


class TestSharedKvPoolContract(unittest.TestCase):
    def test_repo_sources_satisfy_contract(self) -> None:
        if not GENERATE_CPP.exists():
            self.skipTest(f"{GENERATE_CPP} not found")
        src = GENERATE_CPP.read_text(encoding="utf-8", errors="replace")
        self.assertEqual(audit_shared_kv_pool_sources(src), [])

    def test_absent_feature_passes_cleanly(self) -> None:
        self.assertEqual(audit_shared_kv_pool_sources("int main() { return 0; }\n"), [])

    def test_catches_all_four_regressions(self) -> None:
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
        self.assertIn("MISSING_SLOT_TRUNCATE:nan_flush_idle", errs)
        self.assertIn("ASYNC_COMMIT_TRUNCATE_RACE", errs)
        self.assertIn("FATAL_EXIT_ON_ATOMIC_POOL_OOM:prefill", errs)

    def test_compliant_source_passes(self) -> None:
        good = r'''
        // STRATA_SHARED_KV_POOL
        auto evict_idle_shared_kv = [&](int64_t need_pages) {
            park_slot(b);
            bs[b].cached = false;
            release_slot_shared_kv(b);
        };
        if (async_commit_active ? ver.commit_slot_prefixes_async(keep.data(), err) : ver.commit_slots(err)) {}
        if (fin != nullptr) {
            std::printf("BDONE %d %lld %s %.1f%s\n", b, (long long) sl.produced, fin, ms, "");
            sl.active = false;
            sl.cached = o.prompt_cache > 0;
            if (!sl.cached) pending_truncate.push_back(b);
            break;
        }
        if (bs[b].cached) { park_slot((int) b); bs[b].cached = false; release_slot_shared_kv(b); }
        } else if (sl.cached) {
            sl.cached = false;
            sl.partial = false;
            sl.checks.clear();
            release_slot_shared_kv(b);
        }
        if (!sp_ok) {
            if (yielded_at < 0 && (batch_fatal || !stop_req.load())) {
                if (err.find("shared_kv_pool: out of physical pages") != std::string::npos &&
                    cudaPeekAtLastError() == cudaSuccess) {
                    shared_kv_oom = true;
                    break;
                }
                return 1;
            }
        }
        '''
        self.assertEqual(audit_shared_kv_pool_sources(good), [])


if __name__ == "__main__":
    unittest.main()
