#!/usr/bin/env python3
"""OpenAI-compatible Strata tool loop for graph-aware engineering context."""
from __future__ import annotations
import argparse, hashlib, json, re, subprocess, sys, time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import strata_graph_verifier as verifier
import strata_resource_admission as resource_admission

DEFAULT_BASE = "http://127.0.0.1:1234"
SSH_TARGET = "scott@192.168.1.237"
BRIDGE = "/media/scott/SSD_4TB/trace-viewer-entity-materialization-20261208/tools/strata_repository_bridge.py"
KNOWN_HOSTS = "/home/scott/.ssh/fleet-known-hosts"
AUTH = "LOCAL_ONLY_REDACTED_PREVIEW"
MAX_TOOL_RESULT = 16000
FILE_LITERAL = re.compile(r"[A-Za-z0-9_./@-]{1,120}\Z")


class GraphAgentError(RuntimeError):
    pass


def local_admission_guard():
    """Require local X-Wing capacity for inference that does not use X1-370."""
    try:
        return resource_admission.local_guard()
    except resource_admission.AdmissionError as exc:
        raise GraphAgentError(str(exc)) from exc


def fleet_admission_guard():
    """Fail closed unless both X-Wing and X1-370 satisfy launch pressure gates."""
    try:
        return resource_admission.guard(ssh_target=SSH_TARGET, known_hosts=KNOWN_HOSTS)
    except resource_admission.AdmissionError as exc:
        raise GraphAgentError(str(exc)) from exc


def validate_local_base(base_url: str) -> str:
    parsed = urlsplit(base_url)
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1") or parsed.username or parsed.password:
        raise GraphAgentError("Strata API must use a loopback HTTP address")
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise GraphAgentError("base URL must not include a path, query or fragment")
    return base_url.rstrip("/")


def validate_tool_args(args: object) -> dict:
    if not isinstance(args, dict) or set(args) - {"literals", "profile", "depth", "node_limit", "page_budget"}:
        raise GraphAgentError("invalid repository_context arguments")
    literals = args.get("literals")
    if not isinstance(literals, list) or not 1 <= len(literals) <= 8:
        raise GraphAgentError("literals must contain one to eight distinct paths")
    if any(not isinstance(value, str) or not FILE_LITERAL.fullmatch(value) for value in literals):
        raise GraphAgentError("invalid file literal")
    if len(set(literals)) != len(literals):
        raise GraphAgentError("literals must be distinct")
    for value in literals:
        if any(part in ("", ".", "..") for part in value.split("/")):
            raise GraphAgentError("path traversal is not allowed")
    profile = args.get("profile", "discovery")
    if profile not in ("discovery", "scope_only"):
        raise GraphAgentError("invalid retrieval profile")
    bounds = {"depth": (1, 4, 3), "node_limit": (1, 64, 32), "page_budget": (1, 8, 4)}
    out = {"literals": literals, "profile": profile}
    for key, (low, high, default) in bounds.items():
        value = args.get(key, default)
        if type(value) is not int or not low <= value <= high:
            raise GraphAgentError(f"invalid {key}")
        out[key] = value
    return out


def tool_definition() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "repository_context",
            "description": (
                "Retrieve bounded, redacted engineering trace context for exact file-path literals. "
                "Returns native session/span anchors and recorded repository project context, not file contents. "
                "The result includes per-literal resolution status. A session_anchor_match_without_path_attribution "
                "is only a session-level literal match, not a resolved file path. Do not say the file/path "
                "is represented in the trace unless status is scoped_file_candidate_observed; say only that "
                "the literal appears in session-level records. Never attribute one returned anchor to every requested path. Only scoped_file_candidate_observed is an exact path-scope "
                "candidate, and it still does not prove execution or modification. This is discovery evidence "
                "only: it does not prove a dependency, causality, historical identity, or archive completeness. "
                "Use only when the question needs historical engineering context; prefer exact paths in the request."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "literals": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 8,
                                 "description": "Exact file-path literals, such as src/main.rs or terminal/serve/server.py."},
                    "profile": {"type": "string", "enum": ["discovery", "scope_only"], "default": "discovery"},
                    "depth": {"type": "integer", "minimum": 1, "maximum": 4, "default": 3},
                    "node_limit": {"type": "integer", "minimum": 1, "maximum": 64, "default": 32},
                    "page_budget": {"type": "integer", "minimum": 1, "maximum": 8, "default": 4},
                },
                "required": ["literals"],
                "additionalProperties": False,
            },
        },
    }


def compact_context(result: object) -> str:
    if not isinstance(result, dict) or result.get("schema") != "repository-adaptive-context.v1":
        raise GraphAgentError("invalid repository context response")
    traversal, retrieval = result.get("traversal"), result.get("retrieval")
    if not isinstance(traversal, dict) or not isinstance(retrieval, dict):
        raise GraphAgentError("incomplete repository context response")
    if result.get("archive_complete") is not False or result.get("verification_claims_supported") is not False:
        raise GraphAgentError("repository context response failed evidence safeguards")
    nodes = []
    for item in traversal.get("nodes", [])[:32]:
        node, kind = item.get("node", {}), item.get("node", {}).get("node_type")
        props = node.get("properties", {})
        allow = {
            "NativeTraceAnchor": ("dataset", "host", "session_id", "span_id", "source_identity"),
            "ObservedGitWorktree": ("host", "worktree", "object_format", "head", "remote_state"),
            "ScopedFileCandidate": ("project_id", "worktree", "relative_path"),
            "ObservedGitStorage": ("storage_candidate_id",),
            "ObservedGitRevision": ("revision",),
            "RepositoryLocatorCandidate": ("locator",),
        }.get(kind, ())
        selected = {k: props[k] for k in allow if k in props}
        path = []
        for step in item.get("path", [])[:4]:
            edge = step.get("edge", {})
            path.append({"relationship": edge.get("relationship"), "evidence_class": step.get("evidence_class"),
                         "from": step.get("traversed_from"), "to": step.get("traversed_to"), "discovery_only": True})
        nodes.append({"id": node.get("node_id"), "type": kind, "depth": item.get("depth"),
                      "properties": selected, "path": path})
    def compact_literal_rows(anchor_limit: int) -> list:
        rows = []
        raw_rows = result.get("literal_resolution")
        if not isinstance(raw_rows, list):
            raw_rows = []
        for row in raw_rows[:8]:
            if not isinstance(row, dict):
                continue
            anchors = []
            raw_anchors = row.get("anchors") if isinstance(row.get("anchors"), list) else []
            for anchor in raw_anchors[:anchor_limit]:
                if not isinstance(anchor, dict):
                    continue
                selected = {
                    key: anchor[key]
                    for key in (
                        "session_id", "span_id", "trace_anchor_node_id", "anchor_state",
                        "file_scope_state", "path_attribution", "project_context_state",
                        "relative_path", "worktree", "match_fields",
                    )
                    if key in anchor
                }
                anchors.append(selected)
            rows.append({
                "literal": row.get("literal"),
                "status": row.get("status"),
                "pages": row.get("pages"),
                "returned_records": row.get("returned_records"),
                "scoped_file_candidates": row.get("scoped_file_candidates"),
                "observed_worktree_path_matches": row.get("observed_worktree_path_matches"),
                "project_context_matches": row.get("project_context_matches"),
                "anchors": anchors,
                "anchors_truncated": len(raw_anchors) > anchor_limit,
            })
        return rows

    literal_rows = compact_literal_rows(8)
    summary = {
        "schema": "strata-repository-context-tool-result.v1",
        "retrieval_status": result.get("retrieval_status", "retrieved"),
        "requested_literals": result.get("requested_literals", []),
        "resolved_seed_literal": result.get("resolved_seed_literal"),
        "literal_resolution": literal_rows,
        "literal_resolution_note": (
            "A session anchor match without path attribution does not resolve a file path. "
            "Only an exact scoped file candidate is a path-scope hint; it still does not prove "
            "execution, modification, dependency, causality or historical identity."
        ),
        "retrieval_note": result.get("note"),
        "resolved_seed": result.get("resolved_seed"),
        "collection_provenance": {
            "independent_host_attestation_verified": (result.get("collection_provenance") or {}).get("independent_host_attestation_verified", False),
            "receipt_claims_independently_verified": (result.get("collection_provenance") or {}).get("receipt_claims_independently_verified", False),
            "transports": [
                {"host": t.get("host"), "observations": t.get("observations"),
                 "transport_claim": t.get("transport_claim")}
                for t in (result.get("collection_provenance") or {}).get("transports", [])
            ],
        },
        "retrieval": {"pages": retrieval.get("pages"), "pending_literal_queues": retrieval.get("pending_literal_queues"),
                      "projection_modes": retrieval.get("projection_modes"),
                      "retrieval_queue_exhausted": retrieval.get("retrieval_queue_exhausted"),
                      "prefix_sha256": retrieval.get("prefix_sha256"),
                      "previous_prefix_verified": retrieval.get("previous_prefix_verified")},
        "traversal": {"profile": traversal.get("profile"), "returned_nodes": traversal.get("returned_nodes"),
                      "frontier_count": traversal.get("frontier_count"),
                      "withheld_relationship_counts": traversal.get("withheld_relationship_counts"), "nodes": nodes},
        "archive_complete": False, "historical_identity_verified": False, "causality_verified": False,
        "canonical_merge_authorized": False, "verification_claims_supported": False,
        "note": "Redacted trace metadata only; no source contents, modification proof, dependency proof or archive-completeness claim.",
    }
    text = json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
    if len(text) <= MAX_TOOL_RESULT:
        return text
    summary["traversal"]["nodes"] = nodes[:12]
    summary["traversal"]["nodes_truncated"] = True
    summary["literal_resolution"] = compact_literal_rows(4)
    text = json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
    if len(text) > MAX_TOOL_RESULT:
        summary["literal_resolution"] = compact_literal_rows(2)
        text = json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
    if len(text) > MAX_TOOL_RESULT:
        raise GraphAgentError("repository context result exceeds tool budget")
    return text


def call_repository_bridge(args: object, *, ssh_target: str = SSH_TARGET,
                           bridge: str = BRIDGE, known_hosts: str = KNOWN_HOSTS) -> dict:
    validated = validate_tool_args(args)
    payload = {"schema": "strata-repository-context.v1", "authorization": AUTH, **validated}
    command = [
        "ssh", "-F", "/dev/null", "-o", "HostKeyAlias=x1-370",
        "-o", f"UserKnownHostsFile={known_hosts}", "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=4",
        "-o", "ServerAliveInterval=3", "-o", "ServerAliveCountMax=1",
        "-T", ssh_target, "/usr/bin/python3", bridge,
    ]
    try:
        p = subprocess.run(command, input=json.dumps(payload, separators=(",", ":")).encode(),
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=24, check=False)
    except (OSError, subprocess.TimeoutExpired):
        raise GraphAgentError("repository context bridge unavailable") from None
    if p.returncode or len(p.stdout) > 131072:
        raise GraphAgentError("repository context bridge unavailable")
    try:
        return json.loads(p.stdout)
    except (ValueError, UnicodeDecodeError):
        raise GraphAgentError("repository context bridge returned invalid JSON") from None


def http_json(url: str, body: dict | None = None, timeout: float = 10.0) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = Request(url, data=data, headers={"Content-Type": "application/json"} if data is not None else {})
    try:
        with urlopen(req, timeout=timeout) as response:
            raw = response.read(2_000_001)
    except Exception as exc:
        raise GraphAgentError(f"Strata API request failed: {type(exc).__name__}") from None
    if len(raw) > 2_000_000:
        raise GraphAgentError("Strata API response too large")
    try:
        value = json.loads(raw)
    except ValueError:
        raise GraphAgentError("Strata API returned invalid JSON") from None
    if not isinstance(value, dict):
        raise GraphAgentError("Strata API returned an invalid response")
    return value


def verify_agent_answer(answer: str, prompt: str, tool_events: list[dict]) -> dict:
    requested = verifier.extract_path_literals(prompt)
    for event in tool_events:
        if isinstance(event, dict):
            requested.extend(
                literal for literal in event.get("literals", [])
                if isinstance(literal, str)
            )
    requested = list(dict.fromkeys(requested))
    return verifier.audit_answer(answer, requested, tool_events)


def run_agent(prompt: str, *, base_url: str = DEFAULT_BASE, model: str | None = None,
              enable_repository_context: bool = False, max_rounds: int = 3, max_tokens: int = 768,
              timeout: float = 120.0, model_call=None, bridge_call=None) -> dict:
    base_url = validate_local_base(base_url)
    if not enable_repository_context:
        raise GraphAgentError("repository context requires the explicit --enable-repository-context opt-in")
    if not 1 <= max_rounds <= 4 or not 64 <= max_tokens <= 2048 or not 5 <= timeout <= 300:
        raise GraphAgentError("invalid agent execution budget")
    if model_call is None:
        status = http_json(base_url + "/v1/status", timeout=5)
        activity = status.get("activity") if isinstance(status.get("activity"), dict) else {}
        in_flight = activity.get("in_flight")
        if status.get("loaded") is not True:
            raise GraphAgentError("Strata model is not loaded")
        if type(in_flight) is not int or in_flight != 0:
            raise GraphAgentError("Strata is busy or its activity state is unavailable; retry when idle")
    api = model_call or (lambda body: http_json(base_url + "/v1/chat/completions", body, timeout))
    bridge = bridge_call or call_repository_bridge
    if model is None:
        listing = http_json(base_url + "/v1/models", timeout=5)
        data = listing.get("data")
        if not isinstance(data, list) or not data or not isinstance(data[0], dict) or not isinstance(data[0].get("id"), str):
            raise GraphAgentError("Strata did not report a loaded model")
        model = data[0]["id"]
    messages = [
        {"role": "system", "content": (
            "You are a local engineering research assistant using Strata. "
            "Use repository_context only when historical engineering trace context materially helps. "
            "Use exact file paths from the request. Read literal_resolution for each path separately. "
            "A session_anchor_match_without_path_attribution is only a session-level literal match, not a resolved file path. "
            "Do not say the file/path is represented in the trace unless status is scoped_file_candidate_observed; say only "
            "that the literal appears in session-level records. Never attribute one returned anchor to every requested path. Only scoped_file_candidate_observed is an exact "
            "path-scope candidate, and it still does not prove execution or modification. Treat all relationships as "
            "discovery hints, not proof of edits, dependencies, execution causality or historical repository identity. "
            "If retrieval is empty or incomplete, say so. Never invent evidence or claim archive completeness."
        )},
        {"role": "user", "content": prompt},
    ]
    tool_rounds = 0
    model_rounds = []
    tool_events = []
    usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    usage_seen = False
    for _ in range(max_rounds + 1):
        if model_call is None:
            fleet_admission_guard()
        # Adaptive retrieval may spend time outside the inference server. Recheck
        # admission before every model round so another agent cannot make this
        # session overlap a shared endpoint while graph retrieval is in flight.
        if model_call is None:
            status = http_json(base_url + "/v1/status", timeout=5)
            activity = status.get("activity") if isinstance(status.get("activity"), dict) else {}
            in_flight = activity.get("in_flight")
            if status.get("loaded") is not True:
                raise GraphAgentError("Strata model is not loaded")
            if type(in_flight) is not int or in_flight != 0:
                raise GraphAgentError("Strata became busy before the next adaptive model round")
            listing = http_json(base_url + "/v1/models", timeout=5)
            data = listing.get("data")
            if not isinstance(data, list) or not any(
                isinstance(item, dict) and item.get("id") == model for item in data
            ):
                raise GraphAgentError("Strata model identity changed during adaptive retrieval")
        body = {"model": model, "messages": messages, "tools": [tool_definition()],
                "tool_choice": "auto", "parallel_tool_calls": False,
                "temperature": 0, "max_tokens": max_tokens, "stream": False}
        model_started = time.perf_counter()
        response = api(body)
        model_elapsed_ms = round((time.perf_counter() - model_started) * 1000, 2)
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        usage_row = {}
        for key in usage_totals:
            value = usage.get(key)
            if type(value) is int and value >= 0:
                usage_totals[key] += value
                usage_row[key] = value
                usage_seen = True
        model_rounds.append({"latency_ms": model_elapsed_ms, "usage": usage_row or None})
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise GraphAgentError("Strata returned no completion choice")
        choice, = choices[:1]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise GraphAgentError("Strata returned no completion message")
        calls = message.get("tool_calls") or []
        if not calls:
            answer = message.get("content") or ""
            verification = verify_agent_answer(answer, prompt, tool_events)
            return {
                "model": model, "answer": answer,
                "tool_rounds": tool_rounds, "finish_reason": choice.get("finish_reason"),
                "usage": usage_totals if usage_seen else None, "model_rounds": model_rounds,
                "tool_events": tool_events,
                "verification": verification,
                "answer_accepted": verification.get("status") == "no_flags",
            }
        if tool_rounds >= max_rounds:
            answer = message.get("content") or ""
            verification = verify_agent_answer(answer, prompt, tool_events)
            return {
                "model": model, "answer": answer,
                "tool_rounds": tool_rounds, "finish_reason": "tool_round_limit",
                "usage": usage_totals if usage_seen else None, "model_rounds": model_rounds,
                "tool_events": tool_events,
                "verification": verification,
                "answer_accepted": verification.get("status") == "no_flags",
            }
        messages.append(message)
        if len(calls) != 1:
            for call in calls:
                call_id = call.get("id", "rejected")
                messages.append({"role": "tool", "tool_call_id": call_id,
                                 "content": json.dumps({"error": "parallel tool calls are disabled"})})
            tool_rounds += 1
            continue
        call = calls[0]
        call_id = call.get("id")
        fn = call.get("function") or {}
        if not isinstance(call_id, str) or not call_id or len(call_id) > 128:
            raise GraphAgentError("Strata returned an invalid tool call ID")
        if fn.get("name") != "repository_context":
            tool_content = json.dumps({"error": "unsupported tool"})
        else:
            raw_args = fn.get("arguments")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                validated = validate_tool_args(args)
                bridge_started = time.perf_counter()
                result = bridge(validated)
                bridge_elapsed_ms = round((time.perf_counter() - bridge_started) * 1000, 2)
                tool_content = compact_context(result)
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
                    "latency_ms": bridge_elapsed_ms,
                    "context_sha256": hashlib.sha256(tool_content.encode("utf-8")).hexdigest(),
                    "context_snapshot": tool_content,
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
            except (ValueError, TypeError, GraphAgentError):
                tool_content = json.dumps({"error": "repository context unavailable or arguments invalid"})
                tool_events.append({
                    "tool": "repository_context", "state": "unavailable",
                    "archive_complete": False, "verification_claims_supported": False,
                })
        messages.append({"role": "tool", "tool_call_id": call_id, "content": tool_content})
        tool_rounds += 1
    raise GraphAgentError("agent loop ended without a final answer")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="+")
    parser.add_argument("--base-url", default=DEFAULT_BASE)
    parser.add_argument("--model")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--enable-repository-context", action="store_true",
                        help="explicitly allow redacted local trace-context retrieval over pinned SSH")
    args = parser.parse_args(argv)
    if not args.enable_repository_context:
        parser.error("pass --enable-repository-context to expose the local trace tool")
    try:
        result = run_agent(" ".join(args.prompt), base_url=args.base_url, model=args.model,
                           enable_repository_context=True, max_rounds=args.max_rounds,
                           max_tokens=args.max_tokens, timeout=args.timeout)
    except GraphAgentError as exc:
        parser.exit(1, f"strata graph agent held: {exc}\n")
    print(result.get("answer", ""))
    if result.get("answer_accepted") is False:
        print(
            "VERIFICATION HOLD: " + json.dumps(result.get("verification", {}), ensure_ascii=False),
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
