#!/usr/bin/env python3
"""Deterministic guardrails for explicit provenance claims in Strata answers."""
from __future__ import annotations

import re


PATH_RESOLUTION = re.compile(
    r"\b(?:resolved\s*[—:-]\s*exact|exact\s+path[- ]scope\s+candidate\s+observed|"
    r"resolved\s+file[- ]path|file[- ]path\s+(?:is|was)\s+resolved|"
    r"path\s+(?:is|was)\s+resolved|scoped\s+file\s+candidate|"
    r"(?:file|path)\s+(?:is|was|were)\s+(?:present|referenced|resolved|matched)\s+in\s+(?:the\s+)?trace\s+graph|"
    r"(?:file|path|literal)\s+(?:was|were|is|are)\s+resolved\s+against\s+(?:the\s+)?trace\s+graph|"
    r"(?:files|paths|literals?)\s+(?:were|are|have\s+been)\s+resolved\s+against\s+(?:the\s+)?trace\s+graph|"
    r"[A-Za-z0-9_.\-/]+\.(?:py|rs|js|ts)\s+(?:is|was|were)\s+present\s+in\s+(?:the\s+)?trace\s+graph)\b",
    re.IGNORECASE,
)
ANCHOR_PRESENCE = re.compile(
    r"\b(?:a|an|the)?\s*(?:native\s+)?trace\s+anchors?\s+(?:was|were)\s+returned\b|"
    r"\b(?:path|literal|file)\s+(?:is|was|are|were)\s+(?:represented|present|referenced)\s+in\s+(?:the\s+)?(?:trace|graph)\b",
    re.IGNORECASE,
)
EXECUTION_CLAIM = re.compile(
    r"\b(?:[A-Za-z0-9_.\-/]+\.(?:py|rs|js|ts)|(?:this|the)\s+(?:file|path|module|script))"
    r"\s+(?:was|were|has\s+been|have\s+been|is|are)\s+"
    r"(?:executed|invoked|modified|edited|changed|called|used|compiled|involved)\b",
    re.IGNORECASE,
)
ANCHOR_ABSENCE = re.compile(
    r"\bno\s+(?:native\s+)?trace\s+anchors?\s+(?:(?:was|were)\s+)?returned\b(?!\s+that\s+is\s+scoped\s+to\s+this\s+path)",
    re.IGNORECASE,
)
PATH_ABSENCE = re.compile(
    r"\bno\s+(?:exact\s+)?(?:resolved\s+)?file[- ]path\b|"
    r"\bno\s+path[- ]scope\s+candidate\b|"
    r"\bpath\s+attribution\s+(?:is\s+)?not\s+established\b|"
    r"\bno\s+(?:native\s+)?trace\s+anchor\s+was\s+returned\s+that\s+is\s+scoped\s+to\s+this\s+path\b",
    re.IGNORECASE,
)
CROSS_PATH_CLAIM = re.compile(
    r"\b(?:(?:both|two|multiple)\s+(?:files|paths)\s+(?:were|are|have\s+been|appear\s+to\s+be)\s+"
    r"(?:involved|present|observed|resolved|referenced|matched|used|executed|co[- ]located)|"
    r"co[- ]occurrence|co[- ]occurred|co[- ]located\s+(?:within|in)\s+the\s+same\s+session)\b",
    re.IGNORECASE,
)
FILE_EXISTENCE_CLAIM = re.compile(
    r"\b(?:existence\s+of\s+both\s+files|both\s+files\s+exist|"
    r"file\s+existence\s+(?:is\s+)?confirmed|confirmed\s+by\s+path)\b",
    re.IGNORECASE,
)
PATH_LITERAL = re.compile(
    r"(?<![A-Za-z0-9_.-])(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+"
    r"\.(?:py|rs|js|ts|md|toml|yaml|yml|json|sh|sql)\b"
)


def extract_path_literals(text: str) -> list[str]:
    """Extract explicit repository-like path literals from a prompt."""
    return list(dict.fromkeys(PATH_LITERAL.findall(text)))


CARDINALITY_CLAIM = re.compile(
    r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:distinct\s+)?(?:sessions?|session_id(?:\s+values?)?|source_identity(?:\s+values?)?|"
    r"source\s+identities|independent\s+sources?|worktrees?(?:\s+nodes?)?|storage\s+nodes?)\b",
    re.IGNORECASE,
)
PROVENANCE_IDENTIFIER = re.compile(
    r"\b(?:sess|session|span|eng|infra|platform|origin|release|local|trace|repo)"
    r"[-_:/][A-Za-z0-9_.:/-]+\b",
    re.IGNORECASE,
)
PATH_NEGATION = (
    "no resolved", "not resolved", "not a resolved", "no path attribution",
    "without path attribution", "not established", "no exact path",
    "not a path-scope candidate", "no path-scope candidate",
)
ANCHOR_NEGATION = (
    "no anchor", "zero anchor", "no_anchor_match", "0 anchors", "zero anchors",
    "not represented", "no trace", "no matching anchor", "not an anchor", "not observed",
)
EXECUTION_NEGATION = (
    "does not prove execution", "not proof of execution", "no evidence of execution",
    "not executed", "not used", "not involved", "not called", "not changed",
    "no evidence it was used", "no evidence of use", "unknown: whether", "whether it was",
    "not confirm that", "not confirmed that", "not confirmed", "does not confirm", "cannot confirm", "not evidence that",
    "does not establish that", "does not prove that the file was",
    "does not prove modification", "not proof of modification",
    "no evidence of modification", "not modified", "not invoked",
)
CROSS_PATH_NEGATION = re.compile(
    r"\b(?:not|no|never|cannot|does\s+not|do\s+not)\b.{0,180}"
    r"\b(?:both\s+(?:files|paths)|same\s+session|co[- ]occur(?:rence|red)?|co[- ]located)\b",
    re.IGNORECASE,
)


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


def _contains_any(window: str, terms: tuple[str, ...]) -> bool:
    lowered = window.casefold()
    return any(term in lowered for term in terms)


def _has_positive_anchor_claim(window: str) -> bool:
    for match in ANCHOR_PRESENCE.finditer(window):
        nearby = window[max(0, match.start() - 40): min(len(window), match.end() + 55)]
        if re.search(r"anchors?\s+returned\s*(?:\|\s*)?(?:[:=]\s*)?(?:0|zero)\b", nearby, re.IGNORECASE):
            continue
        if re.search(r"no\s+(?:native\s+)?trace\s+anchor\s+(?:was\s+)?returned", nearby, re.IGNORECASE):
            continue
        if re.search(r"\bnot\s+represented\b", nearby, re.IGNORECASE):
            continue
        return True
    return False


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
            "verifier_version": "0.2",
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
        windows = _windows(answer, literal)
        if not windows:
            continue
        path_claim = any(
            PATH_RESOLUTION.search(window) and not _contains_any(window, PATH_NEGATION)
            for window in windows
        )
        anchor_claim = any(
            _has_positive_anchor_claim(window) and not _contains_any(window, ANCHOR_NEGATION)
            for window in windows
        )
        execution_windows = _windows(answer, literal, radius=320)
        execution_claim = any(
            EXECUTION_CLAIM.search(window) and not _contains_any(window, EXECUTION_NEGATION)
            for window in execution_windows
        )
        absence_windows = _windows(answer, literal, radius=320)
        anchor_absence_claim = False
        path_scoped_anchor_absence = False
        for window in absence_windows:
            if ANCHOR_ABSENCE.search(window):
                lowered = window.casefold()
                if "scoped" in lowered and ("path" in lowered or "file" in lowered):
                    path_scoped_anchor_absence = True
                else:
                    anchor_absence_claim = True
        path_absence_claim = path_scoped_anchor_absence or any(
            PATH_ABSENCE.search(window) for window in absence_windows
        )

        if not evidence_available and status == "not_queried" and (anchor_absence_claim or path_absence_claim):
            flags.append({
                "code": "unsupported_absence_claim_without_graph_evidence",
                "literal": literal,
                "reason": "The answer asserts that a path or anchor is absent although no graph lookup was supplied.",
            })
        elif status == "session_anchor_match_without_path_attribution" and anchor_absence_claim:
            flags.append({
                "code": "anchor_absence_overclaim",
                "literal": literal,
                "reason": "Session-level anchor records exist for this literal.",
            })

        if path_claim:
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

        if anchor_claim and status in ("no_anchor_match", "no_native_trace_anchor", "not_queried"):
            flags.append({
                "code": "anchor_presence_overclaim",
                "literal": literal,
                "reason": f"No matching anchor evidence is recorded for this literal ({status}).",
            })

        if execution_claim:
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
    if not evidence_available:
        identifiers = list(dict.fromkeys(
            value for value in PROVENANCE_IDENTIFIER.findall(answer)
            if value.casefold() not in {"session_id", "source_identity"}
            and value not in requested_literals
        ))
        if identifiers:
            flags.append({
                "code": "unsupported_provenance_identifiers",
                "literal": None,
                "reason": "The answer invents or asserts provenance identifiers without graph evidence.",
                "identifiers": identifiers[:12],
            })

    cross_path_claim = False
    for match in CROSS_PATH_CLAIM.finditer(answer):
        prefix = answer[max(0, match.start() - 180):match.start()]
        suffix = answer[match.end():min(len(answer), match.end() + 90)]
        context = prefix + match.group() + suffix
        if CROSS_PATH_NEGATION.search(context):
            continue
        if re.search(r"\b(?:unknown|not established|not supplied|no evidence)\b", suffix, re.IGNORECASE):
            continue
        cross_path_claim = True
        break
    if len(requested_literals) > 1 and cross_path_claim:
        if any(status != "scoped_file_candidate_observed" for status in effective.values()):
            flags.append({
                "code": "unsupported_cross_path_attribution",
                "literal": None,
                "reason": "The answer links requested paths without exact scoped-file candidates for every path.",
            })

    if not evidence_available and FILE_EXISTENCE_CLAIM.search(answer):
        flags.append({
            "code": "unsupported_file_existence_claim",
            "literal": None,
            "reason": "The answer asserts repository file existence without repository or graph evidence.",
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
        "verifier_version": "0.2",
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
