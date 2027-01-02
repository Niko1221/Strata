"""Compare like-for-like TSVs emitted by serve_decision_probe.cpp.

Run all the host cases first. The minimum set is for follow-up experiments,
augmented with deterministic out-of-set audit sampling and an unchanged negative
control. A match covers these scheduling outcomes only, never device execution.
"""
import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from decision_replay import (
    DEFAULT_SEARCH_BUDGET,
    audit_sample,
    classify_diff_files,
    parse_metadata_line,
    select_with_fallback,
)

PROBE_SCHEMA = "strata-decision-table-v1"
EXPECTED_AXES = "path,requested"
ALLOWED_PROFILES = frozenset({"multi", "stock"})
EXPECTED_COLUMNS = ["path", "requested", "resident", "decode_rows", "result"]
DEFAULT_PROTOCOL_ID = "strata-val-campaign-v1"


@dataclass(frozen=True)
class ProbeTable:
    """Validated decision table paired with its git-tree and axis header."""

    meta: dict
    rows: dict


def read_probe(path, *, require_header=True):
    """Read and validate one serve_decision_probe TSV fail-closed."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"{path}: empty probe file")
    idx = 0
    meta = {}
    if lines[0].startswith("#"):
        meta = parse_metadata_line(
            lines[0],
            expected_schema=PROBE_SCHEMA,
            required_keys=("schema", "git_tree", "axes"),
        )
        if meta["axes"] != EXPECTED_AXES:
            raise ValueError(f"{path}: unexpected axes {meta['axes']!r} (expected {EXPECTED_AXES!r})")
        if "profile" in meta and meta["profile"] not in ALLOWED_PROFILES:
            raise ValueError(f"{path}: unexpected profile {meta['profile']!r}")
        idx = 1
    elif require_header:
        raise ValueError(f"{path}: missing required metadata header (expected {PROBE_SCHEMA})")
    if idx >= len(lines):
        raise ValueError(f"{path}: missing column header")
    reader = csv.reader(lines[idx:], delimiter="\t")
    if next(reader, None) != EXPECTED_COLUMNS:
        raise ValueError(f"{path}: unexpected probe columns")
    rows = {}
    for row_num, fields in enumerate(reader, start=idx + 2):
        if len(fields) != 5:
            raise ValueError(f"{path}:{row_num}: ragged row ({len(fields)} columns, expected 5)")
        adapter, request, resident, width, result = fields
        try:
            req_i, res_i, wid_i = int(request), int(resident), int(width)
        except ValueError as exc:
            raise ValueError(f"{path}:{row_num}: non-integer counts") from exc
        key = (adapter, req_i)
        if not adapter or req_i < 1 or res_i < 0 or wid_i < 0 or key in rows or not result:
            raise ValueError(f"{path}:{row_num}: invalid or repeated case {key}")
        if not (0 <= wid_i <= res_i <= req_i):
            raise ValueError(
                f"{path}:{row_num}: inconsistent counts (decode_rows={wid_i}, resident={res_i}, requested={req_i})"
            )
        if result == "ok":
            if res_i == 0 or wid_i != res_i:
                raise ValueError(f"{path}:{row_num}: 'ok' requires resident > 0 and decode_rows == resident")
        elif result == "split":
            if not (0 < wid_i < res_i):
                raise ValueError(f"{path}:{row_num}: 'split' requires 0 < decode_rows < resident")
        else:
            if res_i != 0 or wid_i != 0:
                raise ValueError(f"{path}:{row_num}: rejection result {result!r} requires resident == 0 and decode_rows == 0")
        rows[key] = (res_i, wid_i, result)
    if not rows:
        raise ValueError(f"{path}: probe contains zero decision rows")
    return ProbeTable(meta=meta, rows=rows)


def _unwrap_runs(runs):
    if len(runs) < 2:
        raise ValueError("need baseline and at least one candidate table")
    metas = []
    tables = []
    for item in runs:
        if isinstance(item, ProbeTable):
            metas.append(item.meta)
            tables.append(item.rows)
        elif isinstance(item, dict):
            metas.append({})
            tables.append(item)
        else:
            raise ValueError(f"unsupported table type: {type(item).__name__}")
    has_meta = [bool(m) for m in metas]
    if any(has_meta) and not all(has_meta):
        raise ValueError("cannot mix headered and headerless decision tables")
    if all(has_meta):
        base_meta = metas[0]
        for idx, meta in enumerate(metas[1:], start=1):
            for field in ("schema", "axes", "profile"):
                if base_meta.get(field) != meta.get(field):
                    raise ValueError(
                        f"candidate {idx} metadata mismatch on {field}: "
                        f"{base_meta.get(field)!r} vs {meta.get(field)!r}"
                    )
    return metas, tables


def _select_negative_control(baseline, candidates, paths, requests, seed):
    unchanged = [
        (p, n)
        for p in paths
        for n in requests
        if all(run[p, n] == baseline[p, n] for run in candidates)
    ]
    if not unchanged:
        return None
    admitted = [item for item in unchanged if baseline[item][0] > 0]
    pool = admitted if admitted else unchanged
    pick = min(
        pool,
        key=lambda item: (hashlib.sha256(f"{seed}:neg:{item[0]}:{item[1]}".encode("utf-8")).hexdigest(), item),
    )
    return dict(path=pick[0], requested=pick[1], decision=baseline[pick])


def compare(
    runs,
    *,
    diff_files=None,
    invalidated_domains=(),
    budget=DEFAULT_SEARCH_BUDGET,
    audit_seed=None,
    protocol_id=DEFAULT_PROTOCOL_ID,
):
    """Compare aligned rectangular decision tables with fail-closed fallback and audit sampling."""
    metas, tables = _unwrap_runs(runs)
    baseline = tables[0]
    paths = sorted({p for p, _ in baseline})
    requests = sorted({n for _, n in baseline})
    if (not baseline or len(baseline) != len(paths) * len(requests)
            or any(run.keys() != baseline.keys() for run in tables[1:])):
        raise ValueError("need aligned, rectangular decision tables")

    rows = {n: tuple(run[p, n] for run in tables for p in paths) for n in requests}
    pairs = [(i, i + j * len(paths)) for j in range(1, len(tables)) for i in range(len(paths))]

    changes = []
    any_diff = False
    for run in tables[1:]:
        changed = {}
        for p in paths:
            diff = [n for n in requests if run[p, n] != baseline[p, n]]
            if diff:
                any_diff = True
                first = diff[0]
                changed[p] = dict(
                    first=first,
                    count=len(diff),
                    before=baseline[p, first],
                    after=run[p, first],
                )
        changes.append(changed)

    diff_info = classify_diff_files(diff_files)
    invalidated = set(invalidated_domains or ())
    fallback_reasons = []
    cpu_unsettleable = False
    if diff_info["unmodeled_paths"]:
        cpu_unsettleable = True
        fallback_reasons.append(
            "diff touches unmodeled kernel/numerical/runtime paths: "
            + ", ".join(diff_info["unmodeled_paths"][:8])
        )
    if diff_info["executable_code_changed"] and not any_diff:
        cpu_unsettleable = True
        fallback_reasons.append(
            "zero L2 decision diff on executable code change (CPU-unsettleable, e.g. kernel-only change)"
        )
    hit_invalidated = sorted(invalidated.intersection(diff_info["domains"]))
    if invalidated and not diff_files:
        fallback_reasons.append(
            "selector invalidated for domain(s) " + ", ".join(sorted(invalidated))
            + " and diff_files omitted (fail-closed)"
        )
    elif hit_invalidated:
        fallback_reasons.append("selector invalidated for domain(s): " + ", ".join(hit_invalidated))

    plan = select_with_fallback(rows, pairs=pairs, budget=budget, force_exhaustive_reasons=fallback_reasons)
    selected = plan["selected"]
    for run, changed in zip(tables[1:], changes):
        for p, info in changed.items():
            diff_set = {n for n in requests if run[p, n] != baseline[p, n]}
            info["witness"] = next(n for n in selected if n in diff_set)

    trees = [m.get("git_tree", "unknown") for m in metas]
    if audit_seed:
        seed = audit_seed
    else:
        if trees and all(t != "unknown" for t in trees):
            tree_digest = hashlib.sha256("|".join(trees).encode("utf-8")).hexdigest()[:16]
        else:
            tree_digest = hashlib.sha256(
                repr([sorted(t.items()) for t in tables]).encode("utf-8")
            ).hexdigest()[:16]
        seed = f"{protocol_id}:{tree_digest}"

    audit_requests = () if plan["mode"] == "exhaustive_fallback" else audit_sample(requests, selected, seed=seed)
    neg_control = _select_negative_control(baseline, tables[1:], paths, requests, seed)

    return dict(
        schema=metas[0].get("schema", "legacy"),
        axes=metas[0].get("axes", "path,requested"),
        git_trees=trees,
        paths=paths,
        cases_per_run=len(baseline),
        selection_mode=plan["mode"],
        cpu_unsettleable=cpu_unsettleable,
        fallback_reasons=plan["reasons"],
        diff_classification=diff_info,
        requests=selected,
        audit_seed=seed,
        audit_requests=audit_requests,
        negative_control=neg_control,
        differences=changes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", nargs="+", type=Path)
    parser.add_argument("--diff-file", action="append", default=[], help="changed repo file path (repeatable)")
    parser.add_argument("--diff-list", type=Path, help="file containing one changed repo path per line")
    parser.add_argument("--invalidated-domain", action="append", default=[], help="domain with invalidated selector")
    parser.add_argument("--budget", type=int, default=DEFAULT_SEARCH_BUDGET)
    parser.add_argument("--audit-seed", default=None)
    parser.add_argument("--allow-legacy-header", action="store_true", help="allow headerless legacy probe TSVs")
    args = parser.parse_args()
    diff_files = list(args.diff_file)
    if args.diff_list:
        diff_files.extend(line.strip() for line in args.diff_list.read_text(encoding="utf-8").splitlines() if line.strip())
    paths = [args.baseline, *args.candidate]
    result = compare(
        [read_probe(p, require_header=not args.allow_legacy_header) for p in paths],
        diff_files=diff_files or None,
        invalidated_domains=args.invalidated_domain,
        budget=args.budget,
        audit_seed=args.audit_seed,
    )
    print(json.dumps(dict(files=[str(p) for p in paths], **result), indent=2))
