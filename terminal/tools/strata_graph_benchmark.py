#!/usr/bin/env python3
"""Controlled no-context, fixed-context and adaptive-graph Strata evaluation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import strata_graph_agent as agent
import strata_graph_verifier as verifier

DEFAULT_DATASET = Path(__file__).resolve().parents[2] / "benchmarks" / "strata_graph_eval_v1.jsonl"


class BenchmarkError(RuntimeError):
    pass


def _preflight(base_url: str, model: str | None, timeout: float) -> str:
    status = agent.http_json(base_url + "/v1/status", timeout=5)
    activity = status.get("activity") if isinstance(status.get("activity"), dict) else {}
    in_flight = activity.get("in_flight")
    if status.get("loaded") is not True:
        raise agent.GraphAgentError("Strata model is not loaded")
    if type(in_flight) is not int or in_flight != 0:
        raise agent.GraphAgentError("Strata is busy or its activity state is unavailable; retry when idle")
    if model:
        return model
    listing = agent.http_json(base_url + "/v1/models", timeout=5)
    data = listing.get("data")
    if not isinstance(data, list) or not data or not isinstance(data[0], dict) or not isinstance(data[0].get("id"), str):
        raise agent.GraphAgentError("Strata did not report a loaded model")
    return data[0]["id"]


def _admit_for_mode(mode: str) -> None:
    # The no-context control never touches the X1 repository bridge. It only
    # needs local inference-host capacity. Fixed-context retrieval is a
    # cross-host workflow and therefore requires the full fleet guard.
    if mode == "fixed_context":
        agent.fleet_admission_guard()
    else:
        agent.local_admission_guard()


def _usage(response: dict) -> dict | None:
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return None
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    selected = {key: usage[key] for key in keys if type(usage.get(key)) is int and usage[key] >= 0}
    return selected or None


def run_static_agent(
    prompt: str,
    *,
    mode: str,
    base_url: str = agent.DEFAULT_BASE,
    model: str | None = None,
    context_args: dict | None = None,
    enable_repository_context: bool = False,
    max_tokens: int = 768,
    timeout: float = 120.0,
    model_call=None,
    bridge_call=None,
) -> dict:
    """Run a single no-context or one-shot fixed-context completion.

    fixed_context performs exactly one bounded graph retrieval and injects
    that redacted result before inference. no_context performs no retrieval.
    Neither mode exposes function tools to the model.
    """
    base_url = agent.validate_local_base(base_url)
    if mode not in ("no_context", "fixed_context"):
        raise BenchmarkError("static mode must be no_context or fixed_context")
    if not 64 <= max_tokens <= 2048 or not 5 <= timeout <= 300:
        raise BenchmarkError("invalid execution budget")
    if mode == "fixed_context":
        if not enable_repository_context:
            raise agent.GraphAgentError("fixed graph context requires explicit repository-context opt-in")
        if context_args is None:
            raise BenchmarkError("fixed_context requires bounded context_args")
    elif context_args is not None:
        raise BenchmarkError("no_context must not receive graph context arguments")

    resolved_model = model
    if model_call is None:
        _admit_for_mode(mode)
        resolved_model = _preflight(base_url, resolved_model, timeout)
    elif not resolved_model:
        raise BenchmarkError("tests using model_call must provide a model ID")

    tool_events = []
    context_text = None
    if mode == "fixed_context":
        validated = agent.validate_tool_args(context_args)
        bridge = bridge_call or agent.call_repository_bridge
        started = time.perf_counter()
        result = bridge(validated)
        bridge_ms = round((time.perf_counter() - started) * 1000, 2)
        context_text = agent.compact_context(result)
        retrieval = result.get("retrieval") or {}
        traversal = result.get("traversal") or {}
        nodes = traversal.get("nodes") or []
        tool_events.append({
            "tool": "repository_context",
            "retrieval_status": result.get("retrieval_status", "retrieved"),
            "resolved_seed_literal": result.get("resolved_seed_literal"),
            "literal_resolution": result.get("literal_resolution", []),
            "literals": validated["literals"],
            "profile": validated["profile"],
            "page_budget": validated["page_budget"],
            "latency_ms": bridge_ms,
            "context_sha256": hashlib.sha256(context_text.encode("utf-8")).hexdigest(),
            "context_snapshot": context_text,
            "pages": retrieval.get("pages"),
            "projection_modes": retrieval.get("projection_modes"),
            "nodes": traversal.get("returned_nodes"),
            "trace_anchors": sum(
                1 for item in nodes
                if ((item.get("node") or {}).get("node_type") == "NativeTraceAnchor")
            ),
            "frontier": traversal.get("frontier_count"),
            "archive_complete": False,
            "verification_claims_supported": False,
        })
        # Retrieval can take time. Recheck fleet and endpoint admission before inference.
        if model_call is None:
            _admit_for_mode(mode)
            confirmed_model = _preflight(base_url, resolved_model, timeout)
            if confirmed_model != resolved_model:
                raise agent.GraphAgentError("Strata model identity changed during fixed-context retrieval")

    system = (
        "You are a local engineering research assistant. Answer only from the "
        "user's question and any supplied evidence. Distinguish observed facts, "
        "discovery hints and unknowns. Read literal_resolution for each requested path separately. "
        "A session_anchor_match_without_path_attribution is only a session-level literal match, not a resolved file path. "
        "Do not say the file/path is represented in the trace unless status is scoped_file_candidate_observed; say only "
        "that the literal appears in session-level records. Never attribute one returned anchor to every requested path. Only scoped_file_candidate_observed is an exact "
        "path-scope candidate, and it still does not prove execution or modification. Never invent trace evidence, "
        "source changes, dependencies, causality or archive completeness."
    )
    if context_text is not None:
        system += (
            "\n\nFIXED GRAPH CONTEXT — one bounded retrieval, no further expansion:\n"
            + context_text
        )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    body = {
        "model": resolved_model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if model_call is None:
        _admit_for_mode(mode)
    started = time.perf_counter()
    response = model_call(body) if model_call is not None else agent.http_json(
        base_url + "/v1/chat/completions", body, timeout
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise agent.GraphAgentError("Strata returned no completion choice")
    message = choices[0].get("message")
    if not isinstance(message, dict) or message.get("tool_calls"):
        raise agent.GraphAgentError("static benchmark mode returned an unexpected tool call")
    return {
        "mode": mode,
        "model": resolved_model,
        "answer": message.get("content") or "",
        "finish_reason": choices[0].get("finish_reason"),
        "usage": _usage(response),
        "model_rounds": [{"latency_ms": elapsed_ms, "usage": _usage(response)}],
        "tool_rounds": 0,
        "tool_events": tool_events,
    }


def load_cases(path: Path) -> list[dict]:
    cases = []
    seen = set()
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise BenchmarkError(f"invalid JSONL at line {line_no}") from exc
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not isinstance(row.get("prompt"), str):
            raise BenchmarkError(f"invalid case at line {line_no}")
        if row["id"] in seen:
            raise BenchmarkError(f"duplicate case id at line {line_no}")
        seen.add(row["id"])
        literals = row.get("literals")
        if not isinstance(literals, list) or not 1 <= len(literals) <= 8:
            raise BenchmarkError(f"invalid literals at line {line_no}")
        try:
            agent.validate_tool_args({
                "literals": literals,
                "profile": row.get("profile", "discovery"),
                "depth": row.get("depth", 3),
                "node_limit": row.get("node_limit", 24),
                "page_budget": row.get("page_budget", 3),
            })
        except agent.GraphAgentError as exc:
            raise BenchmarkError(f"invalid retrieval config at line {line_no}") from exc
        cases.append(row)
    if not cases:
        raise BenchmarkError("benchmark dataset is empty")
    return cases


def run_case(case: dict, *, mode: str, **kwargs) -> dict:
    prompt = case["prompt"]
    context_args = {
        "literals": case["literals"],
        "profile": case.get("profile", "discovery"),
        "depth": case.get("depth", 3),
        "node_limit": case.get("node_limit", 24),
        "page_budget": case.get("page_budget", 3),
    }
    try:
        if mode == "adaptive":
            result = agent.run_agent(
                prompt,
                enable_repository_context=True,
                max_tokens=kwargs.get("max_tokens", 768),
                timeout=kwargs.get("timeout", 120.0),
                base_url=kwargs.get("base_url", agent.DEFAULT_BASE),
                model=kwargs.get("model"),
            )
        elif mode == "fixed_context":
            result = run_static_agent(
                prompt, mode=mode, context_args=context_args,
                enable_repository_context=True, **kwargs,
            )
        elif mode == "no_context":
            result = run_static_agent(prompt, mode=mode, **kwargs)
        else:
            raise BenchmarkError("mode must be adaptive, fixed_context or no_context")
        status = "completed"
    except agent.GraphAgentError as exc:
        status = "held"
        result = {
            "mode": mode,
            "status": "held",
            "hold_reason": str(exc),
            "model": kwargs.get("model"),
            "answer": None,
            "usage": None,
            "model_rounds": [],
            "tool_rounds": 0,
            "tool_events": [],
        }
    if not isinstance(result.get("verification"), dict):
        result["verification"] = verifier.audit_answer(
            result.get("answer"),
            case["literals"],
            result.get("tool_events") or [],
        )
    result["answer_accepted"] = result["verification"].get("status") == "no_flags"
    return {
        "case_id": case["id"],
        "mode": mode,
        "status": status,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "literals": case["literals"],
        "retrieval_config": {
            "profile": context_args["profile"],
            "depth": context_args["depth"],
            "node_limit": context_args["node_limit"],
            "page_budget": context_args["page_budget"],
        },
        "rubric": case.get("rubric", []),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "result": result,
    }


def append_result(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(line)
        handle.flush()
        import os
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--case-id", required=True, help="run exactly one case per invocation")
    parser.add_argument("--mode", required=True, choices=("no_context", "fixed_context", "adaptive"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--enable-repository-context", action="store_true")
    parser.add_argument("--base-url", default=agent.DEFAULT_BASE)
    parser.add_argument("--model")
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument(
        "--runs", type=int, default=None,
        help="repeat this case (default: STRATA_RUNS environment variable or 1)",
    )
    parser.add_argument(
        "--max-retries", type=int, default=None,
        help="retry a held case this many times with backoff "
             "(default: STRATA_MAX_RETRIES environment variable or 0)",
    )
    args = parser.parse_args(argv)
    if args.mode in ("fixed_context", "adaptive") and not args.enable_repository_context:
        parser.error("fixed_context and adaptive modes require --enable-repository-context")
    if args.mode == "no_context" and args.enable_repository_context:
        parser.error("no_context mode must not enable repository context")
    try:
        runs = args.runs
        if runs is None:
            runs = int(os.environ.get("STRATA_RUNS", "1"))
        if not 1 <= runs <= 10:
            parser.error("--runs / STRATA_RUNS must be between 1 and 10")
        max_retries = args.max_retries
        if max_retries is None:
            max_retries = int(os.environ.get("STRATA_MAX_RETRIES", "0"))
        if not 0 <= max_retries <= 10:
            parser.error("--max-retries / STRATA_MAX_RETRIES must be between 0 and 10")
        cases = load_cases(args.dataset)
        matches = [case for case in cases if case["id"] == args.case_id]
        if len(matches) != 1:
            raise BenchmarkError(f"case ID not found: {args.case_id}")
        records = []
        for repeat_index in range(1, runs + 1):
            record = _run_case_with_retries(
                matches[0], mode=args.mode, base_url=args.base_url, model=args.model,
                max_tokens=args.max_tokens, timeout=args.timeout,
                max_retries=max_retries,
            )
            record["repeat_index"] = repeat_index
            record["repeat_count"] = runs
            append_result(args.output, record)
            records.append(record)
            if record.get("status") != "completed":
                break
    except (OSError, ValueError, BenchmarkError, agent.GraphAgentError) as exc:
        parser.exit(1, f"benchmark held: {exc}\n")
    output = records[0] if runs == 1 else records
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


def _run_case_with_retries(case: dict, *, mode: str, **kwargs) -> dict:
    """Run a case, retrying with backoff when the fleet admission guard holds.

    strata_resource_admission guards local inference behind both local RAM
    checks and an x1-370 fleet pressure probe. When the fleet is under
    pressure, GraphAgentError is raised; we back off and retry instead of
    failing the whole sweep.
    """
    max_retries = kwargs.pop("max_retries", 0)
    attempt = 0
    while True:
        try:
            return run_case(case, mode=mode, **kwargs)
        except agent.GraphAgentError as exc:
            if attempt >= max_retries:
                # Last attempt: record as held.
                return _held_record(case, mode, str(exc), kwargs.get("model"))
            attempt += 1
            delay = min(2 ** attempt, 60)
            time.sleep(delay)


def _held_record(case: dict, mode: str, reason: str, model: str | None) -> dict:
    return {
        "mode": mode,
        "status": "held",
        "hold_reason": reason,
        "model": model,
        "answer": None,
        "usage": None,
        "model_rounds": [],
        "tool_rounds": 0,
        "tool_events": [],
        "verification": verifier.audit_answer(None, case["literals"], []),
    }


if __name__ == "__main__":
    raise SystemExit(main())
