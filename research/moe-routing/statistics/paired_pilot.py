"""Finite pilot limits and independent, paired checks. No model or third-party dependency."""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from pathlib import Path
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
        return int(r["output"] == tasks[r["task"]]["expected"])
    if metric == "wall_ns":
        return r["wall_ns"]
    return F(r["decode_ns"], r["decode_steps"])


def compare(tasks, rows):
    require(len(rows) == len(tasks) * len(ARMS) == 54, "need all 54 trials")
    require(all(r["status"] == "ok" and moe_eval.text(r["output"]) for r in rows),
            "incomplete pair, failed trial or no visible output")
    by_key = {(r["arm"], r["task"]): r for r in rows}
    require(set(by_key) == {(a, t) for a in ARMS for t in tasks}, "duplicate, missing or unexpected trial")
    p_values = {}
    results = {}
    for old, new in combinations(ARMS, 2):
        contrast = f"{new}_vs_{old}"
        for metric in ("success", "wall_ns", "step_ns"):
            deltas = sorted(measure(by_key[new, t], metric, tasks) - measure(by_key[old, t], metric, tasks)
                            for t in tasks)
            direction = 1 if metric == "success" else -1
            wins = sum(direction * x > 0 for x in deltas)
            losses = sum(direction * x < 0 for x in deltas)
            key = contrast + "." + metric
            p_values[key] = exact_p(wins, losses)
            result = {"wins": wins, "losses": losses, "ties": len(tasks) - wins - losses,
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
    return {"plan_sha256": plan["plan_sha256"], "official_pr_condition": original["official_pr_condition"],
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
