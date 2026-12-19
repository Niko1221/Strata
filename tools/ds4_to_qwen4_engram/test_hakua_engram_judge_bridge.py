"""Round-trip tests for hakua_engram_judge_bridge.py.

Uses throwaway SQLite databases in a temp directory: never the live
C:\\Users\\downl\\.hakua-memory DBs and never a network judge.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import hakua_engram_judge_bridge as bridge
import hakua_llm_judge as judge


EVENT = {
    "type": "engram_contradiction",
    "suffix_hash": 4361147584507015941,
    "order": 3,
    "old_token": 42,
    "new_token": 99,
    "old_provenance_id": 1,
    "new_provenance_id": 2,
    "old_weight": 10.5944,
    "new_weight": 10.5944,
}

EBB_SCHEMA = """
CREATE TABLE memories (
    memory_id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT NOT NULL UNIQUE,
    encoded TEXT NOT NULL,
    cues TEXT DEFAULT '',
    tags TEXT DEFAULT '',
    salience REAL DEFAULT 0.6,
    valence REAL DEFAULT 0.0,
    strength REAL DEFAULT 1.0,
    source TEXT DEFAULT '',
    session_id TEXT DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    state TEXT NOT NULL DEFAULT 'active',
    memory_type TEXT NOT NULL DEFAULT 'episodic',
    access_state TEXT NOT NULL DEFAULT 'accessible',
    belief_id TEXT NOT NULL DEFAULT '',
    belief_version INTEGER NOT NULL DEFAULT 1,
    belief_status TEXT NOT NULL DEFAULT 'current',
    confidence REAL NOT NULL DEFAULT 0.60,
    supersedes_memory_id INTEGER,
    superseded_by_memory_id INTEGER
);
CREATE TABLE memory_relations (
    relation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_memory_id INTEGER NOT NULL,
    target_memory_id INTEGER NOT NULL,
    relation_type TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    UNIQUE(source_memory_id, target_memory_id, relation_type)
);
CREATE TABLE correction_rehearsals (
    rehearsal_id INTEGER PRIMARY KEY AUTOINCREMENT,
    belief_id TEXT NOT NULL,
    old_memory_id INTEGER NOT NULL,
    new_memory_id INTEGER NOT NULL,
    test_query TEXT NOT NULL,
    expected_memory_id INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    old_error_recurred INTEGER NOT NULL DEFAULT 0,
    actual_memory_ids TEXT NOT NULL DEFAULT '[]',
    attempt_count INTEGER NOT NULL DEFAULT 0,
    last_run_at REAL,
    created_at REAL NOT NULL
);
CREATE TABLE memory_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    memory_id INTEGER,
    related_memory_id INTEGER,
    belief_id TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL DEFAULT '',
    payload TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
"""

SEM_SCHEMA = """
CREATE TABLE evaluations (
    evaluation_id TEXT PRIMARY KEY,
    run_id TEXT,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    evaluator_role TEXT NOT NULL,
    verdict TEXT NOT NULL,
    score REAL NOT NULL,
    criteria_json TEXT NOT NULL DEFAULT '{}',
    notes TEXT NOT NULL DEFAULT '',
    suggested_revision TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE memory_state_cache (
    memory_id INTEGER PRIMARY KEY CHECK(memory_id > 0),
    belief_id TEXT NOT NULL DEFAULT '',
    belief_version INTEGER NOT NULL DEFAULT 1 CHECK(belief_version > 0),
    access_state TEXT NOT NULL,
    belief_status TEXT NOT NULL,
    memory_state TEXT NOT NULL,
    retention_at_sync REAL NOT NULL CHECK(retention_at_sync >= 0.0 AND retention_at_sync <= 1.0),
    stability_days REAL NOT NULL CHECK(stability_days > 0.0),
    salience REAL NOT NULL CHECK(salience >= 0.0 AND salience <= 1.0),
    valence REAL NOT NULL CHECK(valence >= -1.0 AND valence <= 1.0),
    confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
    protected INTEGER NOT NULL DEFAULT 0 CHECK(protected IN (0, 1)),
    source_updated_at REAL NOT NULL,
    synced_at REAL NOT NULL
);
"""


class TestHakuaEngramJudgeBridge(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.ebb = root / "ebbinghaus.db"
        self.sem = root / "semantic.db"
        for path, schema in ((self.ebb, EBB_SCHEMA), (self.sem, SEM_SCHEMA)):
            con = sqlite3.connect(path)
            try:
                con.executescript(schema)
            finally:
                con.close()

    def query(self, path: Path, sql: str, args: tuple = ()) -> list[tuple]:
        con = sqlite3.connect(path)
        try:
            return con.execute(sql, args).fetchall()
        finally:
            con.close()

    def memory(self, memory_id: int) -> tuple:
        return self.query(
            self.ebb,
            "SELECT belief_status, confidence, supersedes_memory_id, superseded_by_memory_id"
            " FROM memories WHERE memory_id = ?",
            (memory_id,),
        )[0]

    def test_accept_new_round_trip(self) -> None:
        res = bridge.sync_contradiction_and_judge(
            self.ebb, self.sem, EVENT, verdict="ACCEPT_NEW", judge_score=0.9, judge_notes="newer provenance"
        )
        old_mid, new_mid = res["old_memory_id"], res["new_memory_id"]
        self.assertEqual(res["verdict"], "ACCEPT_NEW")
        self.assertEqual(self.memory(old_mid), ("superseded", 0.2, None, new_mid))
        self.assertEqual(self.memory(new_mid), ("current", 0.9, old_mid, None))
        relations = {r[0] for r in self.query(self.ebb, "SELECT relation_type FROM memory_relations")}
        self.assertEqual(relations, {"contradicts", "supersedes"})
        rehearsal = self.query(self.ebb, "SELECT expected_memory_id FROM correction_rehearsals")[0]
        self.assertEqual(rehearsal[0], new_mid)
        evaluation = self.query(self.sem, "SELECT verdict, score, notes FROM evaluations")[0]
        self.assertEqual(evaluation, ("ACCEPT_NEW", 0.9, "newer provenance"))
        self.assertEqual(self.query(self.sem, "SELECT COUNT(*) FROM memory_state_cache")[0][0], 2)
        self.assertEqual(res["ebbinghaus_counts"]["memories"], 2)

    def test_judge_fn_keep_old(self) -> None:
        def fake_judge(_event: dict) -> judge.JudgeResult:
            return judge.JudgeResult(
                verdict="KEEP_OLD", score=0.8, false_belief_detected=True, reason="hypothetical candidate"
            )

        res = bridge.sync_contradiction_and_judge(self.ebb, self.sem, EVENT, judge_fn=fake_judge)
        old_mid, new_mid = res["old_memory_id"], res["new_memory_id"]
        self.assertEqual(res["verdict"], "KEEP_OLD")
        self.assertEqual(self.memory(old_mid)[0], "current")
        self.assertEqual(self.memory(new_mid)[0], "rejected")
        self.assertEqual(self.memory(old_mid)[3], None)  # old is not superseded
        relations = [r[0] for r in self.query(self.ebb, "SELECT relation_type FROM memory_relations")]
        self.assertEqual(relations, ["contradicts"])
        rehearsal = self.query(self.ebb, "SELECT expected_memory_id FROM correction_rehearsals")[0]
        self.assertEqual(rehearsal[0], old_mid)
        self.assertEqual(res["judge"]["verdict"], "KEEP_OLD")
        self.assertFalse(res["judge"]["fallback_used"])

    def test_judge_failure_never_accepts(self) -> None:
        def failed_judge(_event: dict) -> judge.JudgeResult:
            return judge.JudgeResult(
                verdict="QUARANTINE", score=0.0, false_belief_detected=False,
                reason="Fail-closed quarantine due to judge transport error: timed out",
                fallback_used=True,
            )

        res = bridge.sync_contradiction_and_judge(self.ebb, self.sem, EVENT, judge_fn=failed_judge)
        old_mid, new_mid = res["old_memory_id"], res["new_memory_id"]
        self.assertEqual(res["verdict"], "QUARANTINE")
        self.assertTrue(res["judge"]["fallback_used"])
        self.assertEqual(self.memory(old_mid)[0], "current")
        self.assertEqual(self.memory(old_mid)[3], None)
        self.assertEqual(self.memory(new_mid)[0], "contradicted")
        relations = [r[0] for r in self.query(self.ebb, "SELECT relation_type FROM memory_relations")]
        self.assertEqual(relations, ["contradicts"])
        self.assertEqual(self.query(self.sem, "SELECT verdict FROM evaluations")[0][0], "QUARANTINE")

    def test_no_judge_and_no_verdict_fails_closed(self) -> None:
        res = bridge.sync_contradiction_and_judge(self.ebb, self.sem, EVENT)
        self.assertEqual(res["verdict"], "QUARANTINE")
        self.assertEqual(self.memory(res["old_memory_id"])[0], "current")

    def test_alias_verdicts(self) -> None:
        self.assertEqual(
            bridge.sync_contradiction_and_judge(self.ebb, self.sem, EVENT, verdict="ACCEPT_OLD")["verdict"],
            "KEEP_OLD",
        )
        self.assertEqual(
            bridge.sync_contradiction_and_judge(self.ebb, self.sem, EVENT, verdict="REJECT")["verdict"],
            "QUARANTINE",
        )

    def test_judge_event_uses_injected_llm(self) -> None:
        raw = json.dumps({
            "verdict": "ACCEPT_NEW", "score": 0.75, "false_belief_detected": False, "reason": "mock",
        })
        result = bridge.judge_event(EVENT, llm_fn=lambda _messages: raw)
        self.assertEqual(result.verdict, "ACCEPT_NEW")
        self.assertAlmostEqual(result.score, 0.75)


if __name__ == "__main__":
    unittest.main(verbosity=2)
