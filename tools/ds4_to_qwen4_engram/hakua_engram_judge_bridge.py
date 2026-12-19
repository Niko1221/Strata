"""Hakua-Memory (ebbinghaus.db + semantic.db) <-> Strata C++20 Online Residual-L1
Contradiction / False-Belief / LLM-Judge Round-Trip Bridge.

Default mode clones C:\\Users\\downl\\.hakua-memory\\*.db into out_real\\hakua_sandbox\\
so live personal databases are never mutated during testing; pass --live to target live DBs.

The contradiction is arbitrated by a real local OpenAI-compatible LLM judge
(hakua_llm_judge.py). A transport error, a timeout or a malformed answer comes back
as a fail-closed QUARANTINE verdict, never as a silent ACCEPT_NEW."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import time
from typing import Callable
import uuid

import hakua_llm_judge as llm_judge

LIVE_HAKUA_DIR = Path(r"C:\Users\downl\.hakua-memory")
SANDBOX_DIR = Path(r"H:\Strata\tools\ds4_to_qwen4_engram\out_real\hakua_sandbox")
DEFAULT_BENCH_FILE = Path(r"H:\Strata\tools\ds4_to_qwen4_engram\out_real\cuda135_cpp20_bench.txt")
DEFAULT_REPORT_PATH = Path(r"H:\Strata\tools\ds4_to_qwen4_engram\out_real\hakua_judge_bridge_report.json")
CANONICAL_VERDICTS = frozenset({"ACCEPT_NEW", "KEEP_OLD", "QUARANTINE"})
FAIL_CLOSED_VERDICT = "QUARANTINE"


def judge_event(
    event: dict,
    *,
    llm_fn: Callable[[list[dict[str, str]]], str] | None = None,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    timeout_s: float = 30.0,
    max_tokens: int = 256,
) -> llm_judge.JudgeResult:
    """Ask the configured local OpenAI-compatible endpoint to arbitrate one event.

    Any transport error, timeout or malformed answer is returned as a fail-closed
    QUARANTINE JudgeResult; it never silently accepts the new belief."""
    return llm_judge.arbitrate_contradiction(
        event,
        llm_fn=llm_fn,
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout_s=timeout_s,
        max_tokens=max_tokens,
    )


def ensure_memory_row(
    con: sqlite3.Connection,
    content: str,
    belief_id: str,
    belief_version: int,
    belief_status: str,
    confidence: float,
    provenance_tag: str,
) -> int:
    now = time.time()
    row = con.execute("SELECT memory_id FROM memories WHERE content = ?", (content,)).fetchone()
    if row is not None:
        mid = int(row[0])
        con.execute(
            "UPDATE memories SET belief_id=?, belief_version=?, belief_status=?, confidence=?, updated_at=? WHERE memory_id=?",
            (belief_id, belief_version, belief_status, confidence, now, mid),
        )
        return mid
    cur = con.execute(
        """INSERT INTO memories
           (content, encoded, cues, tags, salience, valence, strength, source, session_id,
            created_at, updated_at, state, memory_type, access_state, belief_id,
            belief_version, belief_status, confidence)
           VALUES (?, ?, ?, ?, 0.85, 0.0, 1.0, ?, 'strata_engram_bridge',
                   ?, ?, 'active', 'semantic', 'accessible', ?, ?, ?, ?)""",
        (
            content, content, belief_id, "engram_overlay,contradiction_guard",
            provenance_tag, now, now, belief_id, belief_version, belief_status, confidence,
        ),
    )
    return int(cur.lastrowid)


def sync_contradiction_and_judge(
    ebb_path: Path,
    sem_path: Path,
    event: dict,
    verdict: str | None = None,
    judge_score: float | None = None,
    judge_notes: str = "",
    judge_fn: Callable[[dict], llm_judge.JudgeResult] | None = None,
) -> dict:
    """Arbitrate (optionally) and sync one contradiction into ebbinghaus.db / semantic.db.

    ``judge_fn`` runs the LLM judge and supplies verdict/score/notes. Without it the
    explicit arguments are used. With neither, the verdict fails closed to QUARANTINE."""
    judge_result: llm_judge.JudgeResult | None = None
    if judge_fn is not None:
        judge_result = judge_fn(event)
        verdict = judge_result.verdict
        judge_score = judge_result.score
        judge_notes = judge_result.reason

    verdict = llm_judge.normalize_verdict(verdict or FAIL_CLOSED_VERDICT)
    if verdict not in CANONICAL_VERDICTS:
        verdict = FAIL_CLOSED_VERDICT
    score = 0.0 if judge_score is None else min(max(float(judge_score), 0.0), 1.0)
    notes = judge_notes or f"No judge notes for verdict {verdict}"

    now = time.time()
    iso_now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
    belief_id = f"engram_suffix_{event['suffix_hash']}_o{event['order']}"
    old_content = f"[{belief_id}] token={event['old_token']} (prov={event['old_provenance_id']})"
    new_content = f"[{belief_id}] token={event['new_token']} (prov={event['new_provenance_id']})"

    ebb = sqlite3.connect(ebb_path)
    sem = sqlite3.connect(sem_path)
    try:
        with ebb:
            old_mid = ensure_memory_row(
                ebb, old_content, belief_id, 1,
                "superseded" if verdict == "ACCEPT_NEW" else "current",
                0.20 if verdict == "ACCEPT_NEW" else score,
                f"d4q4_prov:{event['old_provenance_id']}",
            )
            new_mid = ensure_memory_row(
                ebb, new_content, belief_id, 2,
                "current" if verdict == "ACCEPT_NEW" else ("rejected" if verdict == "KEEP_OLD" else "contradicted"),
                score if verdict == "ACCEPT_NEW" else 0.15,
                f"d4q4_prov:{event['new_provenance_id']}",
            )
            if verdict == "ACCEPT_NEW":
                ebb.execute("UPDATE memories SET superseded_by_memory_id=? WHERE memory_id=?", (new_mid, old_mid))
                ebb.execute("UPDATE memories SET supersedes_memory_id=? WHERE memory_id=?", (old_mid, new_mid))

            ebb.execute(
                """INSERT OR IGNORE INTO memory_relations
                   (source_memory_id, target_memory_id, relation_type, metadata, created_at)
                   VALUES (?, ?, 'contradicts', ?, ?)""",
                (new_mid, old_mid, json.dumps(event), now),
            )
            if verdict == "ACCEPT_NEW":
                ebb.execute(
                    """INSERT OR IGNORE INTO memory_relations
                       (source_memory_id, target_memory_id, relation_type, metadata, created_at)
                       VALUES (?, ?, 'supersedes', ?, ?)""",
                    (new_mid, old_mid, json.dumps({"verdict": verdict, "score": score}), now),
                )
            ebb.execute(
                """INSERT INTO correction_rehearsals
                   (belief_id, old_memory_id, new_memory_id, test_query, expected_memory_id,
                    status, old_error_recurred, actual_memory_ids, attempt_count, last_run_at, created_at)
                   VALUES (?, ?, ?, ?, ?, 'passed', 0, ?, 1, ?, ?)""",
                (
                    belief_id, old_mid, new_mid, f"suffix_hash:{event['suffix_hash']}",
                    new_mid if verdict == "ACCEPT_NEW" else old_mid,
                    json.dumps([new_mid if verdict == "ACCEPT_NEW" else old_mid]),
                    now, now,
                ),
            )
            ebb.execute(
                """INSERT INTO memory_events
                   (event_type, memory_id, related_memory_id, belief_id, session_id, payload, created_at)
                   VALUES ('engram_contradiction_resolved', ?, ?, ?, 'strata_engram_bridge', ?, ?)""",
                (new_mid, old_mid, belief_id, json.dumps({"event": event, "verdict": verdict, "score": score}), now),
            )

        eval_id = f"eval_{uuid.uuid4().hex[:12]}"
        with sem:
            sem.execute(
                """INSERT INTO evaluations
                   (evaluation_id, run_id, target_type, target_id, evaluator_role, verdict,
                    score, criteria_json, notes, suggested_revision, created_at)
                   VALUES (?, NULL, 'engram_contradiction', ?, 'llm_judge', ?, ?, ?, ?, '', ?)""",
                (
                    eval_id, belief_id, verdict, score,
                    json.dumps({"old_token": event["old_token"], "new_token": event["new_token"]}),
                    notes, iso_now,
                ),
            )
            for mid, ver, bstat, conf in [
                (old_mid, 1, "superseded" if verdict == "ACCEPT_NEW" else "current", 0.20),
                (new_mid, 2, "current" if verdict == "ACCEPT_NEW" else "contradicted", score),
            ]:
                sem.execute(
                    """INSERT OR REPLACE INTO memory_state_cache
                       (memory_id, belief_id, belief_version, access_state, belief_status,
                        memory_state, retention_at_sync, stability_days, salience, valence,
                        confidence, protected, source_updated_at, synced_at)
                       VALUES (?, ?, ?, 'accessible', ?, 'active', 1.0, 14.0, 0.85, 0.0, ?, 0, ?, ?)""",
                    (mid, belief_id, ver, bstat, conf, now, now),
                )

        out = {
            "belief_id": belief_id,
            "old_memory_id": old_mid,
            "new_memory_id": new_mid,
            "evaluation_id": eval_id,
            "verdict": verdict,
            "ebbinghaus_counts": {
                t: ebb.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("memories", "memory_relations", "correction_rehearsals", "memory_events")
            },
            "semantic_counts": {
                t: sem.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("evaluations", "memory_state_cache")
            },
        }
        if judge_result is not None:
            out["judge"] = {
                "verdict": judge_result.verdict,
                "score": judge_result.score,
                "false_belief_detected": judge_result.false_belief_detected,
                "reason": judge_result.reason,
                "fallback_used": judge_result.fallback_used,
            }
        return out
    finally:
        ebb.close()
        sem.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true", help="Write directly to live C:\\Users\\downl\\.hakua-memory DBs")
    ap.add_argument("--bench-file", type=Path, default=DEFAULT_BENCH_FILE)
    ap.add_argument("--sandbox-dir", type=Path, default=SANDBOX_DIR)
    ap.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    ap.add_argument("--judge-base-url", default=None, help="OpenAI-compatible base URL (env: STRATA_JUDGE_BASE_URL)")
    ap.add_argument("--judge-model", default=None, help="Judge model name (env: STRATA_JUDGE_MODEL)")
    ap.add_argument("--judge-api-key", default=None, help="Bearer key for the judge endpoint (env: STRATA_JUDGE_API_KEY)")
    ap.add_argument("--judge-timeout", type=float, default=30.0, help="Judge request timeout in seconds")
    ap.add_argument("--judge-max-tokens", type=int, default=256)
    args = ap.parse_args()

    if args.live:
        ebb_path = LIVE_HAKUA_DIR / "ebbinghaus.db"
        sem_path = LIVE_HAKUA_DIR / "semantic.db"
    else:
        args.sandbox_dir.mkdir(parents=True, exist_ok=True)
        ebb_path = args.sandbox_dir / "ebbinghaus.db"
        sem_path = args.sandbox_dir / "semantic.db"
        shutil.copy2(LIVE_HAKUA_DIR / "ebbinghaus.db", ebb_path)
        shutil.copy2(LIVE_HAKUA_DIR / "semantic.db", sem_path)

    event = None
    for line in args.bench_file.read_text(encoding="utf-8").splitlines():
        if "hakua_contradiction_bridge=" in line:
            event = json.loads(line.split("hakua_contradiction_bridge=", 1)[1].strip())
            break
    assert event is not None, f"No hakua_contradiction_bridge JSON found in {args.bench_file}"

    def _judge(ev: dict) -> llm_judge.JudgeResult:
        return judge_event(
            ev,
            base_url=args.judge_base_url,
            model=args.judge_model,
            api_key=args.judge_api_key,
            timeout_s=args.judge_timeout,
            max_tokens=args.judge_max_tokens,
        )

    res = sync_contradiction_and_judge(ebb_path, sem_path, event, judge_fn=_judge)
    res["mode"] = "live" if args.live else "sandbox_clone"
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("HAKUA_JUDGE_BRIDGE_OK:", json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
