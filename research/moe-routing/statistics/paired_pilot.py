"""Finite pilot limits and independent, paired checks. No model or third-party dependency."""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from math import comb
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "design-device"), str(ROOT / "assessment")]
import check_probes  # noqa: E402
import moe_eval  # noqa: E402

ARMS = ("k8", "k16", "k16_alpha")
ALPHA = F(1, 20)
FAMILY = 9
TASK_SHA = "d08f0abf3184be52e647b35550037a2b2d49f0e0afff7e56f87ca8a687ed56a4"
PROBE_SHA = "8e461ef7bf0f00527f5e477a278436a4bc119d620909f9986073ab264f187ca8"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def pinned(path, digest):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, "unexpected input digest")
    return json.loads(data)


def exact_p(wins, losses):
    """Conditional two-sided McNemar for success or sign test for time."""
    require(wins >= 0 and losses >= 0, "counts must be nonnegative")
    total = wins + losses
    left = sum(comb(total, k) for k in range(min(wins, losses) + 1))
    return min(F(1), F(2 * left, 2**total))


def adjust(tests):
    """Holm step-down over the nine predeclared pairs of arm contrast and outcome."""
    require(len(tests) == FAMILY, "all nine tests are required")
    result = {}
    running = F(0)
    for i, key in enumerate(sorted(tests, key=tests.get)):
        running = max(running, min(F(1), (FAMILY - i) * tests[key]))
        result[key] = running
    return result


def family_size_example():
    """Exhaust a global null. Holm rejects anything iff the first step passes."""
    n = 180
    marginal = [[] for _ in range(FAMILY)]
    totals = dict(fixed_9=0, shrink_on_failure=0, two_families_at_5_percent=0)

    def any_rejection(p):
        return min(p) <= ALPHA / len(p)

    for point in range(n):
        success = [F(3, n) if point // 3 == j else F(1) for j in range(3)]
        times = [F(1, n) if point == 9 + j else F(1) for j in range(6)]
        unavailable = point < 9
        if unavailable:
            times = [F(1)] * 6
        family = success + times
        for column, p in zip(marginal, family, strict=True):
            column.append(p)
        reject = min(adjust(dict(enumerate(family))).values()) <= ALPHA
        require(reject == any_rejection(family), "first Holm threshold")
        totals["fixed_9"] += reject
        totals["shrink_on_failure"] += any_rejection(success if unavailable else family)
        totals["two_families_at_5_percent"] += any_rejection(success) or any_rejection(times)
    # The CDF jumps only at the observed values. Check the right endpoint
    # of every tied run via the sorted order statistics.
    valid = all(F(i, n) <= p for col in marginal for i, p in enumerate(sorted(col), 1))
    require(valid, "a marginal p-value is anticonservative")
    return {"points": n, "all_marginals_superuniform": valid,
            **{key: {"any_rejection": count, "fwer": str(F(count, n))} for key, count in totals.items()}}


def min_wins(n, rank):
    require(1 <= rank <= FAMILY and n >= 0, "invalid family rank or sample size")
    cutoff = ALPHA / (FAMILY + 1 - rank)
    return next((k for k in range(n // 2 + 1, n + 1) if exact_p(k, n - k) <= cutoff), None)


def chance(n, q, rank=1):
    """Probability of passing a fixed cutoff in the positive direction given n independent untied pairs."""
    require(0 <= q <= 1, "invalid probability")
    k = min_wins(n, rank)
    if k is None:
        return F(0)
    return sum(comb(n, w) * q**w * (1 - q)**(n - w) for w in range(k, n + 1))


def evidence():
    tasks = pinned(ROOT / "tasks.json", TASK_SHA)
    require(len(tasks) == len({task["id"] for task in tasks}) == 18, "wrong task set")
    receipt = pinned(ROOT / "design-device/probe-results.json", PROBE_SHA)
    check_probes.validate(receipt)
    combine = sum(r["probe"] == "combine" for r in receipt["runs"])
    return {
        "scope": "synthetic CUDA checks and exact limits, no paired model results",
        "global_null_example": family_size_example(),
        "synthetic_checks": {
            "sha256": PROBE_SHA, "combine_processes": combine, "router_processes": len(receipt["runs"]) - combine,
            "numeric_cases_per_combine_process": 34, "k17_rejections_per_combine_process": 5,
            "paired_model_tasks_contributed": 0,
        },
        "pilot": {
            "tasks_sha256": TASK_SHA, "tasks": len(tasks), "planned_trials": len(ARMS) * len(tasks),
            "family_size": FAMILY, "alpha": str(ALPHA),
            "minimum_favourable_pairs_by_holm_rank": {
                str(n): [min_wins(n, r) for r in range(1, FAMILY + 1)] for n in range(19)
            },
            "median_interval_order_statistics": [5, 14],
            "unadjusted_continuous_median_interval_coverage": str(1 - exact_p(4, 14)),
            "fixed_first_cutoff_probability_if_18_untied": {
                str(q): round(float(chance(18, q)), 8) for q in (F(7, 10), F(4, 5), F(9, 10))
            },
        },
    }


def measure(r, metric, tasks):
    if metric == "success":
        return int(r["status"] == "ok" and moe_eval.text(r["output"])
                   and r["output"] == tasks[r["task"]]["expected"])
    if metric == "wall_ns":
        return r["wall_ns"]
    return F(r["decode_ns"], r["decode_steps"])


def compare(tasks, rows):
    require(len(rows) == len(tasks) * len(ARMS) == 54, "need all 54 trials")
    by_key = {(r["arm"], r["task"]): r for r in rows}
    require(set(by_key) == {(a, t) for a in ARMS for t in tasks}, "duplicate, missing or unexpected trial")
    require(all(r["status"] in ("error", "timeout", "truncated") or
                (r["status"] == "ok" and isinstance(r.get("output"), str)) for r in rows),
            "invalid trial status or output")
    timings = all(r["status"] == "ok" and moe_eval.text(r["output"]) for r in rows)
    p_values = {}
    results = {}
    for old, new in combinations(ARMS, 2):
        contrast = f"{new}_vs_{old}"
        for metric in ("success", "wall_ns", "step_ns"):
            key = contrast + "." + metric
            if metric != "success" and not timings:
                # Keep all nine slots without inventing an observed time or a test.
                p_values[key] = F(1)
                results[key] = {"tested": False, "p_exact": None, "p_for_holm": "1"}
                continue
            deltas = sorted(measure(by_key[new, t], metric, tasks) - measure(by_key[old, t], metric, tasks)
                            for t in tasks)
            direction = 1 if metric == "success" else -1
            wins = sum(direction * x > 0 for x in deltas)
            losses = sum(direction * x < 0 for x in deltas)
            p_values[key] = exact_p(wins, losses)
            result = {"tested": True, "wins": wins, "losses": losses, "ties": len(tasks) - wins - losses,
                      "p_exact": str(p_values[key])}
            if metric == "success":
                result["success_rate_delta"] = str(F(wins - losses, len(tasks)))
            else:
                result["median_delta_ns"] = str((F(deltas[8]) + F(deltas[9])) / 2)
                result["unadjusted_median_interval_ns"] = [str(deltas[4]), str(deltas[-5])]
            results[key] = result
    for key, p in adjust(p_values).items():
        results[key]["p_holm"] = str(p)
    return results


def cross_check(tests, original):
    """Reject a disagreement with the frozen decision procedure."""
    for key, result in tests.items():
        contrast, metric = key.split(".")
        expected = original["contrasts"][contrast][metric]
        require(result["tested"] == (expected is not None), "test availability mismatch: " + key)
        if expected is not None:
            require(all(result[k] == expected[k] for k in ("wins", "losses", "ties", "p_holm"))
                    and result["p_exact"] == expected["p"], "score mismatch: " + key)


def initial_blocks(spec):
    """Replay the first shuffle in moe_eval.plan, before the execution shuffle."""
    ids = [t["id"] for t in spec["tasks"]]
    require(len(set(ids)) == len(ids) == 18, "expected 18 distinct tasks")
    Random(spec["seed"]).shuffle(ids)
    return {task: i // 6 for i, task in enumerate(ids)}


def conditional_tests(tasks, rows, tests, *, blocks=None):
    """Sensitivity to balanced order under a pairwise sharp null and no carryover.

    Rows must follow the validated plan. Hold the third arm's position fixed.
    For each of its three positions, six tasks split 3:3 between the two
    possible orders of the remaining pair. Conditioning on the initial
    blocks further splits each group into three pairs. Keep outcomes in slots.
    """
    slots = {t: [] for t in tasks}
    for row in rows:
        slots[row["task"]].append(row)
    require(all(len(block) == 3 and {r["arm"] for r in block} == set(ARMS)
                for block in slots.values()), "invalid three-arm schedule")
    if blocks is not None:
        require(set(blocks) == set(tasks) and set(blocks.values()) == {0, 1, 2}, "invalid block map")
    size, count = (6, 3) if blocks is None else (2, 9)
    subsets = list(combinations(range(size), size // 2))
    total = len(subsets)**count
    out, p_values = {}, {}
    for old, new in combinations(ARMS, 2):
        groups = [[] for _ in range(count)]
        for task, block in slots.items():
            third = next(i for i, row in enumerate(block) if row["arm"] not in (old, new))
            group = third if blocks is None else 3 * blocks[task] + third
            groups[group].append([row for i, row in enumerate(block) if i != third])
        require(all(len(g) == size and sum(a["arm"] == old for a, b in g) == size // 2 for g in groups),
                "unbalanced assignment within conditioning groups")
        for metric in ("success", "wall_ns", "step_ns"):
            key = f"{new}_vs_{old}.{metric}"
            if not tests[key]["tested"]:
                out[key] = {"tested": False, "p_conditional": None, "p_for_holm": "1"}
                p_values[key] = F(1)
                continue
            observed = abs(tests[key]["wins"] - tests[key]["losses"])
            sums = []
            for group in groups:
                changes = [measure(b, metric, tasks) - measure(a, metric, tasks) for a, b in group]
                signs = [(x > 0) - (x < 0) for x in changes]
                sums.append([2 * sum(signs[j] for j in subset) - sum(signs) for subset in subsets])
            extreme = sum(abs(sum(parts)) >= observed for parts in product(*sums))
            # Complement every chosen subset. This involution has no fixed
            # assignment and preserves |wins - losses|, even in the presence of ties.
            require(extreme >= 2 and extreme % 2 == 0, "broken two-sided assignment symmetry")
            p_values[key] = F(extreme, total)
            out[key] = {"tested": True, "assignments": total, "extreme": extreme,
                        "p_conditional": str(p_values[key])}
    for key, p in adjust(p_values).items():
        out[key]["p_holm"] = str(p)
    return out


def pilot(plan_path, runs_path):
    tasks = {t["id"]: t for t in pinned(ROOT / "tasks.json", TASK_SHA)}
    plan = moe_eval.load(plan_path)
    spec = plan["spec"]
    require(plan == moe_eval.plan(spec), "plan digest or order mismatch")
    require(spec["synthetic"] is False and spec["repeats"] == 1 and spec["seed"] == 2026121308
            and spec["cap"] == 96 and spec["timeout_ns"] == 120_000_000_000, "different pilot policy")
    require(spec["tasks"] == list(tasks.values()), "wrong prompts or expected texts")
    require(len(set(spec["engine_sha256"].values())) == 3, "three distinct engine builds required")
    rows = moe_eval.read_runs(plan, runs_path)
    tests = compare(tasks, rows)
    original = moe_eval.score(plan, tasks, rows, [])
    cross_check(tests, original)
    return {"plan_sha256": plan["plan_sha256"], "official_pr_condition": original["official_pr_condition"],
            "failed_attempts": original["failed_attempts"],
            "order_sensitivity": conditional_tests(tasks, rows, tests),
            "block_sensitivity": conditional_tests(tasks, rows, tests, blocks=initial_blocks(spec)),
            "runs_sha256": sha256(runs_path.read_bytes()).hexdigest(), "tests": tests}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path)
    cli.add_argument("--runs", type=Path)
    args = cli.parse_args()
    if bool(args.plan) != bool(args.runs):
        cli.error("supply both --plan and --runs")
    report = pilot(args.plan, args.runs) if args.plan else evidence()
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
