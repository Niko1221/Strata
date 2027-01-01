"""Minimize a finite decision table with fail-closed checks and exhaustive fallback.

Rows are inputs, columns are configurations. Use the table emitted by
pcie_decision_test --dump or serve_decision_probe. Equivalence ends at the
observed input domain and the named operation; kernel-only or unmodeled
runtime changes require exhaustive fallback on hardware.
"""
import hashlib
import itertools
import math
from collections import Counter

COUNTS_SCHEMA = "strata-pcie-counts-v1"
DEFAULT_SEARCH_BUDGET = 65536

_KERNEL_SUFFIXES = (".cu", ".cuh", ".hip", ".metal", ".dp.cpp")
_KERNEL_PREFIXES = (
    "engine/src/kernels/",
    "engine/metal/kernels/",
    "engine/sycl/src/kernels/",
    "engine/src/prefill/",
)
_NUMERIC_PREFIXES = (
    "engine/src/quant/",
    "engine/include/strata/quant/",
)
# Only exact headers directly included and exercised by serve_decision_probe.cpp.
# Any other executable header or runtime file (including kqp_switches.hpp,
# rtx30_serving_policy.hpp, batch_window_planner.hpp, pcie_share_rule.hpp,
# runtime_config.hpp, and app/**) is marked unmodeled and forces exhaustive_fallback.
_EXERCISED_PLANNER_FILES = frozenset({
    "engine/include/strata/execution/engine_builder.hpp",
    "engine/include/strata/execution/execution_capabilities.hpp",
    "engine/include/strata/execution/numerical_contract.hpp",
    "engine/include/strata/execution/qwen4_engine.hpp",
    "engine/include/strata/models/qwen4/descriptor.hpp",
    "engine/include/strata/models/nemochonk/descriptor.hpp",
    "engine/include/strata/models/inkling2/execution.hpp",
    "engine/include/strata/program/serve_execution.hpp",
    "engine/include/strata/qwen35/serve_plan.hpp",
    "engine/include/strata/hy4flash_gguf/serve_execution.hpp",
    "engine/include/strata/ling32/serve_execution.hpp",
    "engine/src/backends/cuda/provider.hpp",
    "engine/src/nemochonk/ncx/ncx_batch_plan.hpp",
    "engine/src/dsv41/ds4_sched.hpp",
    "engine/src/glimmer/glimmer_execution.hpp",
})
_UNMODELED_SCHEDULER_FILES = frozenset({
    "engine/include/strata/program/batch_window_planner.hpp",
    "engine/include/strata/core/rtx30_serving_policy.hpp",
    "engine/include/strata/core/kqp_switches.hpp",
})
_DOCS_PREFIXES = ("docs/", "README.md", "AGENTS.md", "SUPPORTERS.md", "LICENSE")


class BudgetExceededError(ValueError):
    """Exact witness search exceeded its combinatorial budget."""


def parse_metadata_line(line, *, expected_schema, required_keys=("schema", "git_tree", "axes")):
    """Parse a tab-separated `# key=value` metadata header fail-closed."""
    if not line.startswith("#"):
        raise ValueError("missing metadata header line")
    body = line[1:].strip()
    if not body:
        raise ValueError("empty metadata header line")
    meta = {}
    for token in body.split("\t"):
        if "=" not in token:
            raise ValueError(f"malformed metadata field {token!r}")
        key, value = token.split("=", 1)
        key, value = key.strip(), value.strip()
        if not key or not value or key in meta:
            raise ValueError(f"invalid or duplicate metadata key {key!r}")
        meta[key] = value
    missing = [k for k in required_keys if k not in meta]
    if missing:
        raise ValueError(f"metadata header missing required keys {missing}")
    if meta["schema"] != expected_schema:
        raise ValueError(f"unexpected schema {meta['schema']!r} (expected {expected_schema!r})")
    return meta


def distinguishable(rows, keys):
    """Count pairs separated by at least one input, without storing all pairs."""
    width = len(next(iter(rows.values())))
    columns = [rows[k] for k in keys]
    if not columns:
        return 0
    sizes = Counter(zip(*columns)).values()
    return (width * width - sum(n * n for n in sizes)) // 2


def select_inputs(rows, *, pairs=None, budget=DEFAULT_SEARCH_BUDGET):
    """Exact minimum. Removing an essential row merges at least two columns.

    A subset can only merge classes, so equal pair counts prove coverage.
    Pass pairs of column indices to compare each candidate to its own baseline.
    Otherwise preserve every distinction, including between candidates.
    """
    if budget < 1:
        raise ValueError("search budget must be positive")
    width = len(next(iter(rows.values()), ()))
    if not width or any(len(v) != width for v in rows.values()):
        raise ValueError("empty or ragged decision table")
    if pairs is not None:
        pairs = tuple(pairs)
        if any(not (0 <= i < width and 0 <= j < width) for i, j in pairs):
            raise ValueError("comparison outside decision table")

    def covered(keys):
        if pairs is None:
            return distinguishable(rows, keys)
        return sum(any(rows[k][i] != rows[k][j] for k in keys) for i, j in pairs)

    keys = tuple(rows)
    goal = covered(keys)
    required = tuple(k for i, k in enumerate(keys)
                     if covered(keys[:i] + keys[i + 1:]) < goal)
    optional = tuple(k for k in keys if k not in required)
    attempts = 0
    for count in range(len(optional) + 1):
        for extra in itertools.combinations(optional, count):
            attempts += 1
            if attempts > budget:
                raise BudgetExceededError("exact search budget exceeded, use the full table")
            if covered(required + extra) == goal:
                return required + extra
    raise AssertionError("full table must cover itself")


def classify_diff_files(diff_files):
    """Classify changed repo paths to detect unmodeled kernel/numeric/runtime diffs."""
    if not diff_files:
        return dict(domains=[], unmodeled_paths=[], executable_code_changed=False)
    domains = set()
    unmodeled = []
    exec_changed = False
    for raw in diff_files:
        path = str(raw).replace("\\", "/").lstrip("./")
        if not path:
            continue
        if path.startswith(_DOCS_PREFIXES) or path.endswith(".md"):
            domains.add("docs_only")
            continue
        if (path.startswith(("tools/", "engine/tests/", "terminal/tests/"))
                or (path.startswith("engine/src/") and path.endswith("_test.cpp"))):
            domains.add("tests_and_tools")
            continue
        if path.startswith(("engine/", "terminal/", "app/")):
            exec_changed = True
        if path.endswith(_KERNEL_SUFFIXES) or path.startswith(_KERNEL_PREFIXES):
            domains.add("device_kernel")
            unmodeled.append(path)
        elif path.startswith(_NUMERIC_PREFIXES):
            domains.add("numerical_quant")
            unmodeled.append(path)
        elif path in _EXERCISED_PLANNER_FILES:
            domains.add("contract_planner")
        elif path in _UNMODELED_SCHEDULER_FILES or path.startswith("engine/include/strata/scheduler/"):
            domains.add("scheduler")
            unmodeled.append(path)
        elif path.startswith(("engine/", "terminal/", "app/")):
            domains.add("runtime_unmodeled")
            unmodeled.append(path)
        else:
            domains.add("other")
            unmodeled.append(path)
    if len(domains) > 1 and "docs_only" in domains:
        domains.discard("docs_only")
    return dict(
        domains=sorted(domains),
        unmodeled_paths=sorted(unmodeled),
        executable_code_changed=exec_changed,
    )


def select_with_fallback(rows, *, pairs=None, budget=DEFAULT_SEARCH_BUDGET, force_exhaustive_reasons=()):
    """Select witnesses, automatically falling back to the full table when untrusted."""
    keys = tuple(rows)
    if not keys:
        raise ValueError("empty decision table")
    reasons = [r for r in force_exhaustive_reasons if r]
    if reasons:
        # Still validate table shape fail-closed before returning exhaustive keys.
        width = len(next(iter(rows.values()), ()))
        if not width or any(len(v) != width for v in rows.values()):
            raise ValueError("empty or ragged decision table")
        return dict(selected=keys, mode="exhaustive_fallback", reasons=reasons)
    try:
        chosen = select_inputs(rows, pairs=pairs, budget=budget)
        return dict(selected=chosen, mode="exact", reasons=[])
    except BudgetExceededError as exc:
        return dict(selected=keys, mode="exhaustive_fallback", reasons=[str(exc)])


def audit_sample(universe, selected, *, seed, min_samples=2, fraction=0.10):
    """Deterministic SHA-256 keyed out-of-set audit sample from U \\ S."""
    if not isinstance(seed, str) or not seed.strip():
        raise ValueError("audit sampling requires a non-empty deterministic seed")
    if min_samples < 0 or not (0.0 <= fraction <= 1.0):
        raise ValueError("invalid audit sampling parameters")
    selected_set = set(selected)
    remaining = [item for item in universe if item not in selected_set]
    if not remaining:
        return ()
    target = min(len(remaining), max(min_samples, math.ceil(fraction * len(remaining))))
    ranked = sorted(
        remaining,
        key=lambda item: (hashlib.sha256(f"{seed}:{item!r}".encode("utf-8")).hexdigest(), repr(item)),
    )
    return tuple(ranked[:target])


def load_counts(path, *, require_header=False):
    """pcie_decision_test emits one row per miss count, fixed then minimum-one."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError("missing count table")
    idx = 0
    if lines[0].startswith("#"):
        parse_metadata_line(lines[0], expected_schema=COUNTS_SCHEMA, required_keys=("schema", "git_tree"))
        idx = 1
    elif require_header:
        raise ValueError("missing required counts schema header")
    rows = {}
    for line in lines[idx:]:
        parts = line.split()
        if not parts:
            raise ValueError("blank line in count table")
        n, *values = map(int, parts)
        if n != len(rows) or len(values) != 514 or any(x < 0 or x > n for x in values):
            raise ValueError("invalid or truncated count table")
        rows[n] = tuple(values)
    if not rows:
        raise ValueError("missing count table")
    return rows


def read_routes(path):
    """Single-device STRATA_ROUTE_DUMP. Reject ambiguous peer and helper misses."""
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if " | " not in line:
            raise ValueError(f"{path}:{i} malformed route line")
        header, entries = line.split(" | ", 1)
        layer, width, distinct, misses = map(int, header.split())
        experts = set()
        observed = 0
        for entry in entries.split():
            expert, count, residence = map(int, entry.split(":"))
            if expert < 0 or count < 1 or count > width or residence not in (0, 1, 2):
                raise ValueError(f"{path}:{i} invalid expert")
            experts.add(expert)
            observed += residence == 0
        if (layer < 0 or width < 1 or distinct < 1 or len(experts) != distinct or
                len(entries.split()) != distinct or observed != misses):
            raise ValueError(f"{path}:{i} inconsistent route")
        yield layer, width, misses, entries


def screen(table, misses, *, budget=DEFAULT_SEARCH_BUDGET, audit_seed=None):
    """Fit on baseline inputs only. Return both the old and reselected cases."""
    histogram = Counter(misses)
    if not histogram or histogram.keys() - table.keys():
        raise ValueError("empty trace or missing count rows")
    rows = {n: table[n] for n in sorted(histogram)}
    fixed = {n: v[:257] for n, v in rows.items()}
    old_plan = select_with_fallback(fixed, budget=budget)
    new_plan = select_with_fallback(rows, budget=budget)
    old, new = old_plan["selected"], new_plan["selected"]
    pairs = distinguishable(rows, rows)
    seed = audit_seed or hashlib.sha256(repr(sorted(rows.items())).encode("utf-8")).hexdigest()[:16]
    return dict(
        observations=sum(histogram.values()),
        unique=len(rows),
        fixed_classes=len(set(zip(*fixed.values()))),
        classes=len(set(zip(*rows.values()))),
        fixed_cases=old,
        cases=new,
        selection_mode=new_plan["mode"],
        fallback_reasons=new_plan["reasons"],
        audit_cases=audit_sample(tuple(rows), new, seed=seed),
        pairs=pairs,
        missed_before=pairs - distinguishable(rows, old),
        missed_after=pairs - distinguishable(rows, new),
        changed_at_30=sum(freq for n, freq in histogram.items() if rows[n][77] != rows[n][257 + 77]),
    )


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path)
    parser.add_argument("routes", type=Path)
    parser.add_argument("--budget", type=int, default=DEFAULT_SEARCH_BUDGET)
    parser.add_argument("--audit-seed", default=None)
    parser.add_argument("--allow-legacy-header", action="store_true", help="allow headerless legacy counts files")
    args = parser.parse_args()
    print(json.dumps(screen(load_counts(args.counts, require_header=not args.allow_legacy_header),
                            (r[2] for r in read_routes(args.routes)),
                            budget=args.budget, audit_seed=args.audit_seed), indent=2))
