"""Randomized adjacent-period comparison for the integer recurrence.

Use Python 3.12. Only "collect" runs the decoder simulation or times it.
"analyze" verifies the schedule and reconstructs the reports from raw CSV.
"self-test" uses invented integer durations and never times a trajectory.
"""
import argparse
import csv
import importlib.util
import math
from pathlib import Path
import random
import sys
import time
from fractions import Fraction


SEED, ROUNDS, BATCH, N = 20261213, 30, 4, 256
PERIODS = (1, 2, 4, 8, 16, 32)
PAIRS = tuple(zip(PERIODS, PERIODS[1:]))
ALPHA = Fraction(1, 20)
RAW = ("round", "pair_order", "first_K", "second_K", "first_ns", "second_ns")


def schedule():
    rng = random.Random(SEED)
    for r in range(1, ROUNDS + 1):
        pairs = list(PAIRS)
        rng.shuffle(pairs)
        for order, (lo, hi) in enumerate(pairs, 1):
            first, second = (hi, lo) if rng.getrandbits(1) else (lo, hi)
            yield r, order, first, second


def check(condition, message):
    if not condition:
        raise ValueError(message)


def collect(path):
    # Import only the sibling script, including under Python's isolated mode.
    source = Path(__file__).resolve().with_name("recgen_replay.py")
    spec = importlib.util.spec_from_file_location("recgen_replay", source)
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    check((sim.N, sim.D, sim.PERIODS, sim.BATCH) == (N, 256, PERIODS, BATCH), "simulation changed")
    chunks = tuple(256 * ((17 * g + 5) % 23 - 11) for g in range(N))
    check(sim.CHUNKS == chunks and sim.START == (0, 0), "different input sequence")
    # The last complete prefix was replayed K steps ago. The last transition
    # adds one tick to KV and subtracts one tick from the second coordinate.
    expected = {}
    for k in PERIODS:
        m = (N - 1) // k
        state = sum(chunks) + k, sum(chunks) - 2 * chunks[-1] + k - 2
        expected[k] = (state, 0, 0, k * m * (m + 1) // 2, m)
    plan = tuple(schedule())
    run = sim.run

    def timed(k):
        outputs = [None] * BATCH
        start = time.perf_counter_ns()
        for i in range(BATCH):
            outputs[i] = run(k)
        elapsed = time.perf_counter_ns() - start
        check(all(x == expected[k] for x in outputs), f"state mismatch at K={k}")
        return elapsed

    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(RAW)
        for k in PERIODS:
            for _ in range(2):
                check(run(k) == expected[k], f"warm-up mismatch at K={k}")
        for r, order, a, b in plan:
            first = timed(a)
            second = timed(b)
            writer.writerow((r, order, a, b, first, second))
            f.flush()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f, strict=True)
        check(next(reader, None) == list(RAW), "unexpected CSV header")
        rows = [tuple(int(x) for x in row) for row in reader]
    return rows


def binomial_tail(n, k):
    return Fraction(sum(math.comb(n, j) for j in range(k + 1)), 2**n)


def sign_test(positive, negative):
    # Exact two-sided conditional sign test. All ties carry no evidence.
    return min(Fraction(1), 2 * binomial_tail(positive + negative, min(positive, negative)))


def holm(values):
    adjusted = [None] * len(values)
    level = Fraction(0)
    for rank, idx in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        level = max(level, (len(values) - rank) * values[idx])
        adjusted[idx] = min(Fraction(1), level)
    return adjusted


def interval(n):
    # Narrowest symmetric order-statistic interval with >=95% coverage
    # for an IID continuous population median. Ranks are one-based.
    for r in range(n // 2, 0, -1):
        coverage = 1 - 2 * binomial_tail(n, r - 1)
        if coverage >= 1 - ALPHA:
            return r, n - r + 1, coverage
    raise ValueError("too few observations for a finite rank interval")


def median(values):
    x = sorted(values)
    return Fraction(x[(len(x) - 1) // 2] + x[len(x) // 2], 2)


def microseconds(ns):
    return f"{float(ns / (BATCH * N * 1000)):.12f}"


def analyze(rows):
    """Retain ties for medians and rank intervals. Drop only for sign tests."""
    check(len(rows) == ROUNDS * len(PAIRS), "expected exactly 150 pairs")
    diffs = {pair: [] for pair in PAIRS}
    times = {k: [] for k in PERIODS}
    for line, (row, block) in enumerate(zip(rows, schedule()), 2):
        check(len(row) == 6 and row[:4] == block, f"schedule mismatch at line {line}")
        _, _, a, b, ta, tb = row
        check(ta > 0 and tb > 0, f"invalid elapsed time at line {line}")
        times[a].append(ta)
        times[b].append(tb)
        lo, hi = sorted((a, b))
        diffs[lo, hi].append(ta - tb if a == lo else tb - ta)
    summaries = []
    probabilities = []
    for (lo, hi), delta in diffs.items():
        values = sorted(delta)
        positive = sum(x > 0 for x in values)
        negative = sum(x < 0 for x in values)
        ties = len(values) - positive - negative
        p = sign_test(positive, negative)
        probabilities.append(p)
        left, right, coverage = interval(len(values))
        summaries.append(dict(
            small_K=lo, large_K=hi, pairs=len(values), positive=positive, negative=negative,
            ties=ties, sign_n=positive + negative, median_diff_us_per_chunk=microseconds(median(values)),
            ci_low_us_per_chunk=microseconds(values[left - 1]), ci_high_us_per_chunk=microseconds(values[right - 1]),
            lower_rank=left, upper_rank=right, coverage=float(coverage), p_exact=float(p)))
    for row, adjusted in zip(summaries, holm(probabilities)):
        reject = adjusted <= ALPHA
        positive = median(diffs[row["small_K"], row["large_K"]]) > 0
        row.update(p_holm=float(adjusted), reject_holm=int(reject), favors_larger=int(reject and positive))
    # The analytic peak strictly increases with K. A period is nondominated
    # exactly when it beats every smaller period on median latency.
    medians = {k: median(v) for k, v in times.items()}
    periods = [dict(period=k, arms=len(vals), median_us_per_chunk=microseconds(medians[k]),
                    peak_bound=k / 256, nondominated=int(all(medians[k] < medians[j] for j in PERIODS if j < k)))
               for k, vals in times.items()]
    return summaries, periods


def write(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def self_test():
    check(sign_test(30, 0) == Fraction(1, 2**29), "extreme tail")
    check(sign_test(1, 4) == Fraction(3, 8) and sign_test(0, 0) == 1, "mixed signs or ties")
    check(holm([Fraction(i, 100) for i in (4, 1, 2)]) ==
          [Fraction(i, 100) for i in (4, 3, 4)], "Holm step-down")
    check(interval(30)[:2] == (10, 21), "rank interval")
    rows = [(*s, 1000 - s[2], 1000 - s[3]) for s in schedule()]
    check([r[2:4] for r in rows[:5]] == [(2, 1), (16, 8), (2, 4), (32, 16), (8, 4)], "seed")
    pairs, periods = analyze(rows)
    check([r["arms"] for r in periods] == [30, 60, 60, 60, 60, 30], "arm counts")
    check(all(r["positive"] == 30 and r["reject_holm"] == 1 for r in pairs), "orientation")
    ties, flat = analyze([(*s, 5, 5) for s in schedule()])
    check(all(r["ties"] == 30 and r["p_holm"] == 1 for r in ties), "ties")
    check([r["nondominated"] for r in flat] == [1, 0, 0, 0, 0, 0], "flat latency")
    for bad in (rows[:-1], rows[::-1], [(*rows[0][:4], 0, 1)] + rows[1:]):
        try:
            analyze(bad)
        except ValueError:
            continue
        raise AssertionError("invalid data accepted")
    print("Synthetic checks passed. No timing runs were made.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("collect", "analyze"):
        sub = commands.add_parser(mode)
        if mode == "analyze":
            sub.add_argument("csv", type=Path)
        sub.add_argument("--outdir", type=Path, required=True)
    commands.add_parser("self-test")
    args = parser.parse_args()
    if args.mode == "self-test":
        return self_test()
    if args.mode == "collect":
        check(sys.version_info[:2] == (3, 12), "collect requires Python 3.12")
        args.outdir.mkdir(parents=True, exist_ok=False)
        args.csv = args.outdir / "paired_raw.csv"
        collect(args.csv)
    pairs, periods = analyze(read_csv(args.csv))
    if args.mode == "analyze":
        args.outdir.mkdir(parents=True, exist_ok=False)
    write(args.outdir / "paired_results.csv", pairs)
    write(args.outdir / "period_results.csv", periods)
    print("Pointwise rank intervals assume IID paired differences. "
          "Sign tests use the within-pair sharp null without carryover.")
    print(args.outdir)


if __name__ == "__main__":
    main()
