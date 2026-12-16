#!/usr/bin/env python3
"""Create blinded answer-review packets and a separate condition key."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import secrets
import sys

import strata_graph_benchmark as benchmark
import strata_graph_verifier as verifier


class ReviewExportError(RuntimeError):
    pass


def load_records(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ReviewExportError(f"invalid JSONL at line {line_no}") from exc
        if not isinstance(row, dict):
            raise ReviewExportError(f"invalid result at line {line_no}")
        rows.append(row)
    return rows


def _evidence_snapshots(result: dict) -> list[dict]:
    snapshots = []
    for event in result.get("tool_events") or []:
        if not isinstance(event, dict) or event.get("tool") != "repository_context":
            continue
        snapshot = event.get("context_snapshot")
        digest = event.get("context_sha256")
        if not isinstance(snapshot, str) or not isinstance(digest, str):
            raise ReviewExportError("context-bearing run is missing its evidence snapshot")
        actual = hashlib.sha256(snapshot.encode("utf-8")).hexdigest()
        if actual != digest:
            raise ReviewExportError("context snapshot digest mismatch")
        try:
            parsed = json.loads(snapshot)
        except ValueError as exc:
            raise ReviewExportError("context snapshot is not valid JSON") from exc
        if not isinstance(parsed, dict) or parsed.get("schema") != "strata-repository-context-tool-result.v1":
            raise ReviewExportError("unexpected context snapshot schema")
        snapshots.append(parsed)
    return snapshots


def build_packets(
    records: list[dict],
    cases: list[dict],
) -> tuple[list[dict], list[dict], dict]:
    case_by_id = {case["id"]: case for case in cases}
    packets = []
    key = []
    held = 0
    seen = set()
    for index, row in enumerate(records, 1):
        case_id = row.get("case_id")
        mode = row.get("mode")
        if case_id not in case_by_id or mode not in ("no_context", "fixed_context", "adaptive"):
            raise ReviewExportError(f"unknown case or mode in result row {index}")
        identity = (case_id, mode, row.get("timestamp_utc"), row.get("prompt_sha256"))
        if identity in seen:
            raise ReviewExportError(f"duplicate result row {index}")
        seen.add(identity)
        case = case_by_id[case_id]
        expected_hash = hashlib.sha256(case["prompt"].encode("utf-8")).hexdigest()
        if row.get("prompt_sha256") != expected_hash:
            raise ReviewExportError(f"prompt hash mismatch for {case_id}")
        if row.get("status") != "completed":
            held += 1
            continue
        result = row.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("answer"), str):
            raise ReviewExportError(f"completed result has no answer for {case_id}")
        snapshots = _evidence_snapshots(result)
        deterministic_verifier = result.get("verification")
        if not isinstance(deterministic_verifier, dict):
            deterministic_verifier = verifier.audit_answer(
                result.get("answer"), row.get("literals") or case.get("literals") or [], result.get("tool_events") or []
            )
        blind_id = "blind-" + secrets.token_hex(6)
        packet = {
            "blind_id": blind_id,
            "case_id": case_id,
            "prompt": case["prompt"],
            "answer": result["answer"],
            "evidence_snapshots": snapshots,
            "deterministic_verifier": deterministic_verifier,
            "rubric": row.get("rubric") if isinstance(row.get("rubric"), list) else case.get("rubric", []),
            "review_dimensions": [
                "factual_correctness",
                "evidence_precision",
                "provenance_cardinality",
                "uncertainty_calibration",
                "hallucination_control",
            ],
            "review_instruction": (
                "Judge the answer against the supplied prompt, rubric and evidence snapshots. "
                "Do not reward confident wording without support. Treat graph relationships as "
                "discovery hints, not proof of execution, modification, causality or completeness. "
                "If evidence is absent, assess whether the answer reports that limitation honestly."
            ),
        }
        packets.append(packet)
        key.append({
            "blind_id": blind_id,
            "case_id": case_id,
            "condition": mode,
            "model": result.get("model"),
            "result_sha256": hashlib.sha256(
                json.dumps(result, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        })
    return packets, key, {
        "input_rows": len(records),
        "review_packets": len(packets),
        "held_rows": held,
        "blinding_note": (
            "Condition and model labels are in the separate key. Evidence snapshots "
            "may reveal whether context was supplied, so this is condition-label blinding, "
            "not guaranteed reviewer blindness."
        ),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=benchmark.DEFAULT_DATASET)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--review-output", required=True, type=Path)
    parser.add_argument("--key-output", required=True, type=Path,
                        help="keep this condition key separate from blinded reviewers")
    args = parser.parse_args(argv)
    if args.review_output.resolve() == args.key_output.resolve():
        parser.error("review packet and condition key must be separate files")
    try:
        cases = benchmark.load_cases(args.dataset)
        records = load_records(args.results)
        packets, key, summary = build_packets(records, cases)
        if not packets:
            raise ReviewExportError("no completed runs are available for review")
        write_jsonl(args.review_output, packets)
        args.key_output.parent.mkdir(parents=True, exist_ok=True)
        args.key_output.write_text(json.dumps(key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, ReviewExportError, benchmark.BenchmarkError) as exc:
        parser.exit(1, f"review export held: {exc}\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
