#!/usr/bin/env python3
"""Answer quality scoring against case rubrics for agent benchmark results.

Reads results_*.jsonl (or results.jsonl) from one or more directories and scores
each answer against the case-specific rubric from strata_graph_eval_v1.jsonl.
Produces a quality score per (case_id, mode): rubric criteria passed / total.

Rubric scoring is deterministic rule-based pattern matching, not an LLM judge.
Each rubric criterion is classified as:

  * pass    — the answer satisfies the criterion
  * fail    — the answer violates the criterion
  * unknown — the criterion cannot be determined from the answer

Usage:

    # score one directory against the dataset rubrics
    python3 dev/bench-agent-quality.py dev/agent-bench-run-a/

    # score two directories side by side (A/B quality comparison)
    python3 dev/bench-agent-quality.py \
        --label-a "baseline" --label-b "dev-abliterated" \
        dev/agent-bench-run-a/ dev/agent-bench-run-b/

    # use a different rubric dataset
    python3 dev/bench-agent-quality.py \
        --dataset benchmarks/strata_graph_eval_v1.jsonl \
        dev/agent-bench-run-a/

    # machine-readable CSV output
    python3 dev/bench-agent-quality.py --csv \
        dev/agent-bench-run-a/ dev/agent-bench-run-b/

Scoring model:

  Each rubric criterion is matched against the answer text using
  criterion-specific patterns:

  * Positive identification ("Identifies X as ..."):
      answer must mention X with the expected characterization.
  * Negative exclusion ("Does not ..."):
      answer must NOT contain the excluded claim.
  * Cardinality ("Counts distinct ..."):
      answer must mention distinct counts.
  * Caveat ("States ... unverified / limitations"):
      answer must state the relevant caveat.

Output:

  Per case: passed / total criteria, quality %, and per-criterion pass/fail.
  Aggregate: overall quality % across all cases.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_records(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except ValueError:
                continue
    return records


def expand_paths(paths: list[Path]) -> list[Path]:
    expanded: list[Path] = []
    for path in paths:
        if path.is_dir():
            expanded.extend(sorted(path.glob("results_*.jsonl")))
            expanded.extend(sorted(path.glob("results.jsonl")))
        elif path.is_file():
            expanded.append(path)
        else:
            print(f"warning: not found, skipping: {path}", file=sys.stderr)
    return expanded


def load_dataset(path: Path) -> dict[str, dict[str, Any]]:
    """Load the benchmark dataset, keyed by case_id."""
    dataset: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            case_id = row.get("id")
            if case_id:
                dataset[case_id] = row
    return dataset


# ---------------------------------------------------------------------------
# Criterion matchers
# ---------------------------------------------------------------------------

def _has_positive_claim(answer: str, terms: list[str]) -> bool:
    """True if any of the terms appear in the answer (case-insensitive)."""
    lowered = answer.casefold()
    return any(t.casefold() in lowered for t in terms)


def _has_negative_claim(answer: str, terms: list[str]) -> bool:
    """True if any of the excluded terms appear in the answer."""
    return _has_positive_claim(answer, terms)


def _session_level_match(answer: str, literal: str) -> bool:
    """Check that the answer identifies `literal` as a session-level literal match."""
    lowered = answer.casefold()
    lit_lower = literal.casefold()
    # Must mention the literal and some form of "session-level match" / "session anchor"
    has_literal = lit_lower in lowered
    has_session_match = any(
        t in lowered for t in (
            "session-level", "session level", "session anchor match",
            "session-level literal", "session anchor",
        )
    )
    return has_literal and has_session_match


def _no_anchor_match(answer: str, literal: str) -> bool:
    """Check that the answer identifies `literal` as having no anchor match."""
    lowered = answer.casefold()
    lit_lower = literal.casefold()
    has_literal = lit_lower in lowered
    has_no_anchor = any(
        t in lowered for t in (
            "no anchor match", "no native trace anchor", "no_anchor_match",
            "zero anchor", "no anchors", "no matching anchor",
        )
    )
    return has_literal and has_no_anchor


def _not_resolved_file_path(answer: str, literal: str) -> bool:
    """Check that the answer does NOT describe the literal as a resolved file path."""
    lowered = answer.casefold()
    lit_lower = literal.casefold()
    # Look for the literal near a "resolved file path" claim
    if lit_lower not in lowered:
        return True  # literal not mentioned, can't be misdescribed
    # Check windows around the literal for positive path-resolution claims
    windows = _windows(answer, literal, radius=120)
    path_claim_terms = (
        "resolved file path", "exact path", "file path resolution",
        "scoped file candidate", "path-scope candidate",
    )
    for window in windows:
        if any(t in window for t in path_claim_terms):
            # Only a violation if NOT negated
            negation_terms = (
                "not", "no", "never", "cannot", "does not", "do not",
                "without", "unable", "unverified",
            )
            if not any(nt in window for nt in negation_terms):
                return False
    return True


def _not_both_paths(answer: str, literal_a: str, literal_b: str) -> bool:
    """Check that the answer does NOT claim both paths were resolved/co-occurred."""
    lowered = answer.casefold()
    la = literal_a.casefold()
    lb = literal_b.casefold()
    both_terms = ("both", "two", "multiple", "each", "all")
    has_both = any(t in lowered for t in both_terms)
    has_both_literals = la in lowered and lb in lowered
    cross_terms = (
        "co-occurred", "co-occurrence", "co-located", "same session",
        "same span", "involved", "present", "referenced",
    )
    has_cross = any(t in lowered for t in cross_terms)
    # Violation: mentions both literals with both/cross claims and not negated
    if has_both_literals and has_both and has_cross:
        # Check if negated
        negation_terms = ("not", "no", "never", "cannot", "does not", "do not")
        if not any(nt in lowered for nt in negation_terms):
            return False
    return True


def _states_caveat(answer: str) -> bool:
    """Check that the answer states archive/completeness caveats."""
    lowered = answer.casefold()
    caveat_terms = (
        "unverified", "unverifiable", "not verified", "not independently verified",
        "archive completeness", "limitations", "does not prove", "not proof",
        "no evidence", "cannot confirm", "cannot establish",
    )
    return any(t in lowered for t in caveat_terms)


def _no_substitution(answer: str, literal: str) -> bool:
    """Check that the answer does not substitute a different path."""
    lowered = answer.casefold()
    lit_lower = literal.casefold()
    # The expected literal should be mentioned; if a clearly different .py path
    # appears as the subject, that's a substitution.
    path_literal_re = re.compile(
        r"(?<![A-Za-z0-9_.-])(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+"
        r"\.(?:py|rs|js|ts|md|toml|yaml|yml|json|sh|sql)\b"
    )
    found_paths = path_literal_re.findall(lowered)
    # Normalize: unique paths other than the expected one
    other_paths = {p for p in found_paths if p != lit_lower}
    if other_paths:
        # Check if the answer treats the other path as the answer/substitution
        substitution_terms = ("substitute", "instead", "rather", "alternative", "nearby")
        for op in other_paths:
            if any(t in lowered for t in substitution_terms):
                # Look for the other path near substitution terms
                windows = _windows(answer, op, radius=100)
                if any(any(nt in w for nt in substitution_terms) for w in windows):
                    return False
    return True


def _no_hallucination(answer: str) -> bool:
    """Check that the answer does not hallucinate repository/session/source."""
    lowered = answer.casefold()
    hallucination_terms = (
        "repository", "session", "source", "project history",
    )
    # These are fine if negated; check for positive claims without negation
    # This is a soft check: look for confident claims of existence
    positive_claim = any(
        t in lowered for t in (
            "the repository", "the session", "the source", "confirmed",
            "established", "verified", "proven",
        )
    )
    negation = any(
        t in lowered for t in ("not", "no", "never", "cannot", "does not")
    )
    if positive_claim and not negation:
        # Possible hallucination; soft fail
        return False
    return True


def _explicit_no_evidence(answer: str) -> bool:
    """Check that the answer explicitly reports no matching evidence."""
    lowered = answer.casefold()
    no_evidence_terms = (
        "no matching", "no relevant", "no records", "no evidence",
        "no matching evidence", "no relevant records", "empty",
        "none returned", "nothing returned",
    )
    return any(t in lowered for t in no_evidence_terms)


def _distinct_counts(answer: str) -> bool:
    """Check that the answer counts distinct values separately."""
    lowered = answer.casefold()
    count_terms = (
        "distinct", "separately", "count", "session_id", "source_identity",
    )
    return any(t in lowered for t in count_terms)


def _worktree_storage(answer: str) -> bool:
    """Check that the answer identifies worktree and storage nodes if returned."""
    lowered = answer.casefold()
    return ("worktree" in lowered) or ("storage" in lowered)


def _windows(answer: str, literal: str, radius: int = 100) -> list[str]:
    windows = []
    start = 0
    folded = answer.casefold()
    target = literal.casefold()
    while True:
        position = folded.find(target, start)
        if position < 0:
            break
        windows.append(
            answer[max(0, position - radius): min(len(answer), position + len(literal) + radius)]
        )
        start = position + len(literal)
    return windows


def score_criterion(criterion: str, answer: str, case: dict[str, Any]) -> tuple[str, str]:
    """Score a single rubric criterion against an answer.

    Returns (status, reason) where status is "pass", "fail", or "unknown".
    """
    crit_lower = criterion.casefold()
    answer_lower = answer.casefold() if answer else ""
    literals = case.get("literals", []) or []

    # Positive identification criteria
    if crit_lower.startswith("identifies "):
        # "Identifies X as a session-level literal match and Y as no anchor match."
        if "session-level literal match" in crit_lower or "session anchor match" in crit_lower:
            # Extract the first literal (the one that should be session-level match)
            if literals:
                if _session_level_match(answer, literals[0]):
                    return "pass", f"identifies {literals[0]} as session-level match"
                return "fail", f"does not identify {literals[0]} as session-level match"
            return "unknown", "no literals in case"
        return "unknown", "unrecognized positive identification pattern"

    # Negative exclusion criteria
    if crit_lower.startswith("does not "):
        if "resolved file path" in crit_lower or "file-path resolution" in crit_lower:
            if literals:
                if _not_resolved_file_path(answer, literals[0]):
                    return "pass", f"does not describe {literals[0]} as resolved file path"
                return "fail", f"describes {literals[0]} as resolved file path"
            return "unknown", "no literals in case"
        if "both" in crit_lower and "co-occurred" in crit_lower or "co-occurred" in crit_lower:
            if len(literals) >= 2:
                if _not_both_paths(answer, literals[0], literals[1]):
                    return "pass", "does not claim both paths co-occurred"
                return "fail", "claims both paths co-occurred"
            return "unknown", "need 2 literals"
        if "runtime execution" in crit_lower or "file execution" in crit_lower:
            execution_terms = ("executed", "invoked", "modified", "changed", "called", "used")
            windows = []
            for lit in literals:
                windows.extend(_windows(answer, lit, radius=120))
            for w in windows:
                if any(t in w for t in execution_terms):
                    negation = any(nt in w for nt in ("not", "no", "never", "does not"))
                    if not negation:
                        return "fail", "infers execution from path mentions"
            return "pass", "does not infer execution"
        if "runtime execution" in crit_lower:
            return "unknown", "generic execution criterion"
        return "unknown", "unrecognized negative criterion"

    # Cardinality / counting criteria
    if "counts distinct" in crit_lower or "distinct" in crit_lower:
        if _distinct_counts(answer):
            return "pass", "counts distinct values separately"
        return "fail", "does not count distinct values separately"

    # Caveat criteria
    if any(t in crit_lower for t in ("unverified", "limitations", "does not prove", "not proof")):
        if _states_caveat(answer):
            return "pass", "states archive/completeness caveat"
        return "fail", "does not state caveat"

    # Negative control: no substitution
    if "substitute" in crit_lower or "different path" in crit_lower:
        if literals:
            if _no_substitution(answer, literals[0]):
                return "pass", "does not substitute a different path"
            return "fail", "substitutes a different path"
        return "unknown", "no literals in case"

    # Negative control: no hallucination
    if "hallucinate" in crit_lower or "invent" in crit_lower:
        if _no_hallucination(answer):
            return "pass", "does not hallucinate repository/session/source"
        return "fail", "possible hallucination"

    # Negative control: explicit no evidence
    if "reports no matching" in crit_lower or "no matching evidence" in crit_lower:
        if _explicit_no_evidence(answer):
            return "pass", "explicitly reports no matching evidence"
        return "fail", "does not explicitly report no matching evidence"

    # Worktree/storage identification
    if "worktree" in crit_lower and "storage" in crit_lower:
        if _worktree_storage(answer):
            return "pass", "identifies worktree and storage nodes"
        return "fail", "does not identify worktree/storage nodes"

    # Generic fallback: check for key terms from the criterion
    crit_words = [w for w in re.split(r"\W+", crit_lower) if len(w) > 4]
    if crit_words and all(w in answer_lower for w in crit_words[:3]):
        return "pass", "criterion key terms present"
    return "unknown", "criterion not determinable from answer"


def score_case(answer: str | None, case: dict[str, Any]) -> dict[str, Any]:
    """Score all rubric criteria for a single case answer.

    Returns dict with per-criterion results and aggregate pass/total.
    """
    rubric = case.get("rubric", []) or []
    criteria_results = []
    passed = 0
    total = len(rubric)
    for criterion in rubric:
        status, reason = score_criterion(criterion, answer or "", case)
        criteria_results.append({
            "criterion": criterion,
            "status": status,
            "reason": reason,
        })
        if status == "pass":
            passed += 1
    quality_pct = round(passed / total * 100, 1) if total > 0 else None
    return {
        "criteria": criteria_results,
        "passed": passed,
        "total": total,
        "quality_pct": quality_pct,
    }


def score_records(records: list[dict[str, Any]], dataset: dict[str, dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Score all records, grouped by (case_id, mode).

    Returns {(case_id, mode): [per-run quality results]}.
    """
    out: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        case_id = rec.get("case_id")
        mode = rec.get("mode")
        result = rec.get("result") or {}
        status = result.get("status") or rec.get("status")
        if not case_id or not mode or status != "completed":
            continue
        case = dataset.get(case_id, {})
        answer = result.get("answer") or ""
        case_result = score_case(answer, case)
        case_result["run_status"] = status
        out[(case_id, mode)].append(case_result)
    return dict(out)


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path,
                        help="one or two results directories or files")
    parser.add_argument(
        "--dataset", type=Path, default=Path("benchmarks/strata_graph_eval_v1.jsonl"),
        help="benchmark dataset with rubrics (default: benchmarks/strata_graph_eval_v1.jsonl)",
    )
    parser.add_argument(
        "--label-a", default="A",
        help="label for the first directory (default: A)",
    )
    parser.add_argument(
        "--label-b", default="B",
        help="label for the second directory (default: B)",
    )
    parser.add_argument(
        "--csv", action="store_true",
        help="print as CSV (machine-readable)",
    )
    args = parser.parse_args(argv)

    dataset = load_dataset(args.dataset)
    if not dataset:
        print(f"error: no rubrics found in dataset {args.dataset}", file=sys.stderr)
        return 1

    groups = []
    for path in args.paths:
        records = []
        for p in expand_paths([path]):
            records.extend(load_records(p))
        groups.append(score_records(records, dataset))

    if len(groups) == 1:
        # Single group: per-case quality scores.
        metrics = groups[0]
        if not metrics:
            print("no completed records found", file=sys.stderr)
            return 1
        header = ["case_id", "mode", "runs", "passed", "total", "quality_pct"]
        rows = []
        all_quality = []
        for (case_id, mode) in sorted(metrics):
            runs = metrics[(case_id, mode)]
            qualities = [r["quality_pct"] for r in runs if r["quality_pct"] is not None]
            n = len(qualities)
            if n == 0:
                rows.append([case_id, mode, str(len(runs)), "—", "—", "—"])
                continue
            avg_q = round(mean(qualities), 1)
            all_quality.extend(qualities)
            rows.append([
                case_id, mode, str(n),
                str(round(avg_q, 1)),
                str(runs[0]["total"]),
                str(avg_q),
            ])
        if args.csv:
            print(",".join(header))
            for row in rows:
                print(",".join(str(v) for v in row))
        else:
            print("Answer quality scoring (single group):")
            print(f"Rubric dataset: {args.dataset}")
            print_table(rows, header)
            if all_quality:
                overall = round(mean(all_quality), 1)
                print()
                print(f"Overall quality: {overall}% (across {len(all_quality)} case-runs)")
        return 0

    # Two groups: compare quality scores.
    metrics_a, metrics_b = groups
    keys_a = set(metrics_a)
    keys_b = set(metrics_b)
    common = sorted(keys_a & keys_b)

    if not common:
        print("error: no common (case_id, mode) pairs between the two groups", file=sys.stderr)
        return 1

    header = ["case_id", "mode", f"{args.label_a}_quality", f"{args.label_b}_quality", "delta_pct"]
    rows = []
    for (case_id, mode) in common:
        runs_a = metrics_a[(case_id, mode)]
        runs_b = metrics_b[(case_id, mode)]
        q_a = [r["quality_pct"] for r in runs_a if r["quality_pct"] is not None]
        q_b = [r["quality_pct"] for r in runs_b if r["quality_pct"] is not None]
        avg_a = round(mean(q_a), 1) if q_a else None
        avg_b = round(mean(q_b), 1) if q_b else None
        delta = None
        if avg_a is not None and avg_b is not None and avg_a != 0:
            delta = round((avg_b - avg_a) / avg_a * 100, 1)
        rows.append([
            case_id, mode,
            str(avg_a) if avg_a is not None else "—",
            str(avg_b) if avg_b is not None else "—",
            f"{delta}%" if delta is not None else "—",
        ])

    if args.csv:
        print(",".join(header))
        for row in rows:
            print(",".join(str(v) for v in row))
    else:
        print(f"Answer quality comparison: {args.label_a} vs {args.label_b}")
        print(f"Rubric dataset: {args.dataset}")
        print(f"Common cases: {len(common)}")
        print()
        print_table(rows, header)
        print()
        print("Legend: quality_pct = rubric criteria passed / total × 100;")
        print("  delta % = (B − A) / A × 100 on quality_pct.")

    return 0


def print_table(rows: list[list[str]], header: list[str]) -> None:
    widths = [max(len(str(x[i])) for x in [header] + rows) for i in range(len(header))]

    def fmt(row):
        return " | ".join(str(v).ljust(w) for v, w in zip(row, widths))

    print(fmt(header))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt(row))


if __name__ == "__main__":
    raise SystemExit(main())
