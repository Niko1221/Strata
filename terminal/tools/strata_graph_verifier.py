#!/usr/bin/env python3
"""Deterministic guardrails for explicit provenance claims in Strata answers."""
from __future__ import annotations

import re


PATH_RESOLUTION = re.compile(
    r"\b(?:resolved\s*[—:-]\s*exact|exact\s+path[- ]scope\s+candidate\s+observed|"
    r"resolved\s+file[- ]path|file[- ]path\s+(?:is|was)\s+resolved|"
    r"path\s+(?:is|was)\s+resolved|scoped\s+file\s+candidate)\b",
    re.IGNORECASE,
)
ANCHOR_PRESENCE = re.compile(
    r"\b(?:native\s+trace\s+anchor\s+was\s+returned|anchors?\s+returned|"
    r"trace\s+anchor\s+is\s+present|represented\s+in\s+(?:the\s+)?trace)\b",
    re.IGNORECASE,
)
EXECUTION_CLAIM = re.compile(
    r"\b(?:executed|invoked|modified|edited|changed|called|used)\b",
    re.IGNORECASE,
)
CROSS_PATH_CLAIM = re.compile(
    r"\b(?:both\s+(?:files|paths)|same\s+session(?:\s*/\s*span)?|"
    r"co[- ]occurred|co[- ]occurrence|co[- ]located|shared\s+session)\b",
    re.IGNORECASE,
)
CARDINALITY_CLAIM = re.compile(
    r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:distinct\s+)?(?:sessions?|source\s+identities|independent\s+sources?|"
    r"worktrees?|storage\s+nodes?)\b",
    re.IGNORECASE,
)
PATH_NEGATION = (
    "no resolved", "not resolved", "not a resolved", "no path attribution",
    "without path attribution", "not established", "no exact path",
    "not a path-scope candidate", "no path-scope candidate",
)
ANCHOR_NEGATION = (
    "no anchor", "zero anchor", "not represented", "no trace",
    "no matching anchor", "not an anchor", "not observed",
)
EXECUTION_NEGATION = (
    "does not prove execution", "not proof of execution", "no evidence of execution",
    "not executed", "does not prove modification", "not proof of modification",
    "no evidence of modification", "not modified", "not invoked",
)
CROSS_PATH_NEGATION = re.compile(
    r"\b(?:not|no|never|cannot|does\s+not|do\s+not)\b.{0,80}"
    r"\b(?:both\s+(?:files|paths)|same\s+session|co[- ]occur|co[- ]located)\b",
    re.IGNORECASE,
)


def _window(answer: str, literal: str, radius: int = 220) -> str:
    position = answer.casefold().find(literal.casefold())
    if position < 0:
        return ""
    return answer[max(0, position - radius): min(len(answer), position + len(literal) + radius)]


def _contains_any(window: str, terms: tuple[str, ...]) -> bool:
    lowered = window.casefold()
    return any(term in lowered for term in terms)


def _statuses(tool_events: list[dict]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for event in tool_events:
        if not isinstance(event, dict):
            continue
        for row in event.get("literal_resolution") or []:
            if not isinstance(row, dict):
                continue
            literal, status = row.get("literal"), row.get("status")
            if isinstance(literal, str) and isinstance(status, str):
                result.setdefault(literal, []).append(status)
    return result


def _effective_status(values: list[str]) -> str:
    for status in (
        "scoped_file_candidate_observed",
        "session_anchor_match_without_path_attribution",
        "no_anchor_match",
        "no_native_trace_anchor",
    ):
        if status in values:
            return status
    return "not_queried"


def audit_answer(
    answer: str | None,
    requested_literals: list[str],
    tool_events: list[dict] | None = None,
) -> dict:
    """Flag high-confidence unsupported claims; never claims general correctness."""
    if not isinstance(answer, str) or not answer.strip():
        return {
            "schema": "strata-answer-verification.v1",
            "verifier_version": "0.1",
            "status": "not_run",
            "evidence_available": False,
            "flags": [],
            "literal_statuses": {},
            "scope": "explicit_claim_guardrails_only",
        }
    events = tool_events if isinstance(tool_events, list) else []
    statuses = _statuses(events)
    evidence_available = any(
        isinstance(event, dict) and isinstance(event.get("context_snapshot"), str)
        for event in events
    )
    effective = {literal: _effective_status(statuses.get(literal, [])) for literal in requested_literals}
    flags = []

    for literal, status in effective.items():
        window = _window(answer, literal)
        if not window:
            continue
        path_negated = _contains_any(window, PATH_NEGATION)
        anchor_negated = _contains_any(window, ANCHOR_NEGATION)
        execution_negated = _contains_any(window, EXECUTION_NEGATION)
        path_claim = PATH_RESOLUTION.search(window)
        anchor_claim = ANCHOR_PRESENCE.search(window)
        execution_claim = EXECUTION_CLAIM.search(window)

        if path_claim and not path_negated:
            if not evidence_available:
                flags.append({
                    "code": "unsupported_path_resolution",
                    "literal": literal,
                    "reason": "The answer asserts path resolution without graph evidence.",
                })
            elif status != "scoped_file_candidate_observed":
                flags.append({
                    "code": "path_attribution_overclaim",
                    "literal": literal,
                    "reason": f"Graph status is {status}, not an exact scoped-file candidate.",
                })

        if anchor_claim and not anchor_negated and status in ("no_anchor_match", "no_native_trace_anchor", "not_queried"):
            flags.append({
                "code": "anchor_presence_overclaim",
                "literal": literal,
                "reason": f"No matching anchor evidence is recorded for this literal ({status}).",
            })

        if execution_claim and not execution_negated:
            flags.append({
                "code": "unsupported_execution_or_modification_claim",
                "literal": literal,
                "reason": "Session/path discovery metadata does not prove file execution or modification.",
            })

    if not evidence_available and CARDINALITY_CLAIM.search(answer):
        flags.append({
            "code": "unsupported_provenance_cardinality",
            "literal": None,
            "reason": "The answer gives session/source/worktree/storage counts without graph evidence.",
        })

    if len(requested_literals) > 1 and CROSS_PATH_CLAIM.search(answer) and not CROSS_PATH_NEGATION.search(answer):
        if any(status != "scoped_file_candidate_observed" for status in effective.values()):
            flags.append({
                "code": "unsupported_cross_path_attribution",
                "literal": None,
                "reason": "The answer links requested paths without exact scoped-file candidates for every path.",
            })

    # Keep duplicate flags out when one phrase triggers overlapping rules.
    unique = []
    seen = set()
    for flag in flags:
        key = (flag["code"], flag.get("literal"))
        if key not in seen:
            seen.add(key)
            unique.append(flag)
    return {
        "schema": "strata-answer-verification.v1",
        "verifier_version": "0.1",
        "status": "flagged" if unique else "no_flags",
        "evidence_available": evidence_available,
        "literal_statuses": effective,
        "flags": unique,
        "scope": "explicit_claim_guardrails_only",
        "note": (
            "No flags is not a correctness proof. This verifier only catches selected explicit "
            "provenance overclaims; human review remains required."
        ),
    }
