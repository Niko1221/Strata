"""Offline, matched MoE comparison. This program never starts a model."""
import argparse
import hashlib
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
from math import comb
from statistics import mean, median
import json
from pathlib import Path
import random
import re
import unicodedata

ARMS = ("k8", "k16", "k16_alpha")
VERSION = "matched-moe/1"


def require(condition, why):
    if not condition:
        raise ValueError(why)


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def unique_keys(entries):
    obj = dict(entries)
    require(len(obj) == len(entries), "duplicate JSON key")
    return obj


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique_keys,
                      parse_constant=lambda x: require(False, f"invalid number {x}"))


def load(path):
    return parse(Path(path).read_text(encoding="utf-8-sig"))


def text(value):
    return isinstance(value, str) and bool(value.strip())


def natural(value, minimum=0):
    return type(value) is int and value >= minimum


def plan(spec):
    require(isinstance(spec, dict) and type(spec.get("synthetic")) is bool, "set synthetic explicitly")
    for key, names in (("engine_sha256", ARMS), ("gguf_sha256", ("trunk", "ple"))):
        hashes = spec.get(key)
        require(isinstance(hashes, dict) and set(hashes) == set(names)
                and all(text(v) and re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values()), key)
    for key in ("alpha", "hardware", "shared_settings"):
        require(text(spec.get(key)), key)
    for key in ("repeats", "timeout_ns", "seed"):
        require(natural(spec.get(key), int(key != "seed")), key)
    tasks = spec["tasks"]
    require(isinstance(tasks, list) and tasks, "empty tasks")
    seen = set()
    for task in tasks:
        require(isinstance(task, dict), "task")
        for key in ("id", "cluster", "prompt", "language"):
            require(text(task.get(key)), key)
            if key != "language":
                canonical = " ".join(unicodedata.normalize("NFKC", task[key]).casefold().split())
                require((key, canonical) not in seen, f"duplicate {key}")
                seen.add((key, canonical))
        grades = task.keys() & {"expected", "rubric"}
        require(len(grades) == 1 and text(task[next(iter(grades))]), "specify expected or rubric")

    rng = random.Random(spec["seed"])
    ids = [t["id"] for t in tasks]
    rng.shuffle(ids)
    base = {}
    block = []
    for ident in ids:
        if not block:
            block = list(permutations(ARMS))
            rng.shuffle(block)
        base[ident] = block.pop()
    trials = []
    for rep in range(spec["repeats"]):
        rng.shuffle(ids)
        for ident in ids:
            seed, order, start = rng.getrandbits(31), base[ident], rep % 3
            for arm in order[start:] + order[:start]:
                trials.append(dict(seq=len(trials)+1, task=ident, rep=rep+1,
                                   decode_seed=seed, arm=arm))
    payload = dict(version=VERSION, spec=spec, trials=trials)
    return dict(payload, plan_sha256=digest(payload))


def read_runs(p, path):
    require(isinstance(p, dict) and digest(p) == digest(plan(p["spec"])),
            "plan mismatch, check specification and assignment")
    rows = [parse(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines()]
    require(len(rows) == len(p["trials"]), "schedule incomplete or extra rows")
    for r, trial in zip(rows, p["trials"]):
        require(isinstance(r, dict), "schedule row invalid")
        for k, value in dict(trial, plan_sha256=p["plan_sha256"]).items():
            require(type(r.get(k)) is type(value) and r[k] == value,
                    f"schedule mismatch at {trial['seq']} for {k}")
        require(r.get("engine_sha256") == p["spec"]["engine_sha256"][trial["arm"]], "engine_sha256")
        require(r.get("gguf_sha256") == p["spec"]["gguf_sha256"], "gguf_sha256")
        require(r["status"] in ("ok", "timeout", "truncated", "error"), "unknown status")
        if r["status"] == "ok":
            require(isinstance(r.get("output"), str), "output")
            for key in ("wall_ns", "decode_ns", "decode_steps", "generated_tokens", "visible_tokens"):
                require(natural(r.get(key), int(key != "visible_tokens")), key)
            require(r["decode_ns"] <= r["wall_ns"] <= p["spec"]["timeout_ns"], "invalid wall_ns")
            require(r["visible_tokens"] <= r["generated_tokens"], "invalid visible_tokens")
    return rows


def blind_key(r):
    return digest([r["plan_sha256"], r["seq"], r["output"]])


def blind(tasks, rows):
    forms = []
    for r in rows:
        t = tasks[r["task"]]
        if r["status"] == "ok" and "rubric" in t and text(r["output"]):
            forms.append(dict(key=blind_key(r), prompt=t["prompt"], language=t["language"],
                              rubric=t["rubric"], output=r["output"]))
    return sorted(forms, key=lambda x: x["key"])


def judge(tasks, rows, grades):
    needed = {b["key"] for b in blind(tasks, rows)}
    require(isinstance(grades, list) and len(grades) == len(needed), "incomplete or duplicate grades")
    ok = {}
    for g in grades:
        checks = ("language_ok", "content_ok", "format_ok")
        require(isinstance(g, dict) and text(g.get("reviewer")) and text(g.get("note"))
                and all(type(g.get(k)) is bool for k in checks), "invalid grades")
        require(g.get("key") in needed, "stale or duplicate grades")
        needed.remove(g["key"])
        ok[g["key"]] = all(g[k] for k in checks)

    def passed(r):
        if r["status"] != "ok" or not text(r["output"]):
            return False
        t = tasks[r["task"]]
        return r["output"] == t["expected"] if "expected" in t else ok[blind_key(r)]
    return passed


def exact_sign(wins, losses):
    # A paired binary sign test is the conditional exact McNemar test.
    n = wins + losses
    return min(Fraction(1), Fraction(2 * sum(comb(n, i)
                           for i in range(min(wins, losses)+1)), 1 << n))


def number(x):
    return int(x) if x.denominator == 1 else float(x)


def test_delta(deltas, lower_is_better):
    wins = sum((d < 0 if lower_is_better else d > 0) for d in deltas)
    ties = deltas.count(0)
    losses = len(deltas) - wins - ties
    return dict(wins=wins, losses=losses, ties=ties, p=str(exact_sign(wins, losses)),
                median_delta=number(median(deltas)), mean_delta=number(mean(deltas)))


def holm(tests, family_size):
    # Unavailable timings count as p=1 in the fixed family.
    last = Fraction(0)
    for rank, test in enumerate(sorted(tests, key=lambda item: Fraction(item["p"]))):
        last = max(last, min(Fraction(1), Fraction(test["p"]) * (family_size-rank)))
        test["p_holm"] = str(last)
        test["improvement"] = last <= Fraction(1, 20) and test["wins"] > test["losses"]


def decomposition(base, candidate):
    # Exact symmetric decomposition per paired task, repetition.
    def terms(a, b):
        n, m = a["decode_steps"], b["decode_steps"]
        x, y = a["step_ns"], b["step_ns"]
        total = b["wall_ns"] - a["wall_ns"]
        return (total - (b["decode_ns"]-a["decode_ns"]),
                (m-n)*(x+y)/2, (y-x)*(m+n)/2, total)

    columns = zip(*(terms(a, b) for a, b in zip(base, candidate, strict=True)))
    return {k: number(Fraction(sum(values), len(values))) for k, values in
            zip(("overhead", "count", "step_cost", "total"), columns, strict=True)}


def score(p, tasks, rows, grades):
    passed = judge(tasks, rows, grades)
    rows = [dict(r, status="empty") if r["status"] == "ok" and not text(r["output"])
            else dict(r) for r in rows]
    failures = sum(r["status"] != "ok" for r in rows)
    by_arm = {a: {i: [] for i in tasks} for a in ARMS}
    for r in rows:
        by_arm[r["arm"]][r["task"]].append(r)
        if not failures:
            r["step_ns"] = Fraction(r["decode_ns"], r["decode_steps"])

    metrics = ("wall_ns", "step_ns", "decode_ns", "decode_steps", "generated_tokens", "visible_tokens")
    stats, arms = {}, {}
    for a, groups in by_arm.items():
        s = {"success": [int(all(map(passed, group))) for group in groups.values()]}
        statuses = Counter(r["status"] for g in groups.values() for r in g)
        arms[a] = dict(passed_tasks=sum(s["success"]), statuses=dict(statuses))
        if not failures:
            for key in metrics:
                s[key] = [median([Fraction(r[key]) for r in group]) for group in groups.values()]
            arms[a]["medians"] = {key: number(median(s[key])) for key in metrics}
        stats[a] = s

    contrasts = {}
    tests = []
    for base, arm in combinations(ARMS, 2):
        change = {key: [Fraction(b-a) for a, b in zip(stats[base][key], stats[arm][key], strict=True)]
                  for key in stats[base]}
        pair = {}
        contrasts[f"{arm}_vs_{base}"] = pair
        for key in ("success", "wall_ns", "step_ns"):
            pair[key] = None
            if key in change:
                pair[key] = test_delta(change[key], key != "success")
                tests.append(pair[key])
        pair["descriptive_median_delta"] = None
        pair["mean_wall_delta_ns"] = None
        if not failures:
            pair["descriptive_median_delta"] = {key: number(median(change[key])) for key in metrics[2:]}
            pair["mean_wall_delta_ns"] = decomposition(
                [r for group in by_arm[base].values() for r in group],
                [r for group in by_arm[arm].values() for r in group])
    holm(tests, 9)
    synthetic = p["spec"]["synthetic"]
    return dict(version=VERSION, synthetic=synthetic, plan_sha256=p["plan_sha256"],
                tasks=len(tasks), repeats=p["spec"]["repeats"], attempts=len(rows),
                failed_attempts=failures, family_size=9, arms=arms, contrasts=contrasts,
                **decision(contrasts, synthetic))


def decision(contrasts, synthetic):
    def both(pair):
        if pair["wall_ns"] is None:
            return False
        return (pair["success"]["improvement"] and pair["wall_ns"]["improvement"]
                and pair["wall_ns"]["median_delta"] < 0)

    primary = both(contrasts["k16_alpha_vs_k8"])
    added = both(contrasts["k16_alpha_vs_k16"])
    return dict(alpha_vs_k8_both=primary, alpha_vs_k16_both=added,
                official_pr_condition="requires_review" if primary and not synthetic else "not_met")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plan")
    p.add_argument("spec")
    p.add_argument("output")
    for command in ("blind", "score"):
        c = commands.add_parser(command)
        c.add_argument("plan")
        c.add_argument("runs")
        c.add_argument("output")
        if command == "score":
            c.add_argument("--grades")
    try:
        args = parser.parse_args(argv)
        if args.command == "plan":
            result = plan(load(args.spec))
        else:
            p = load(args.plan)
            rows = read_runs(p, args.runs)
            tasks = {t["id"]: t for t in p["spec"]["tasks"]}
            if args.command == "blind":
                result = blind(tasks, rows)
            else:
                grades = load(args.grades) if args.grades else []
                hashes = dict(runs_sha256=digest(rows), grades_sha256=digest(grades))
                result = dict(score(p, tasks, rows, grades), **hashes)
        data = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        with open(args.output, "x", encoding="utf-8", newline="\n") as out:
            out.write(data)
    except FileExistsError:
        parser.error("destination exists")
    except (OSError, ValueError, TypeError, KeyError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
