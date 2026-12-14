"""Audit the public timing record. Repetitions of a prompt are one comparison."""

import json
import math
import statistics
from fractions import Fraction
from pathlib import Path


def sign_test(deltas):
    """Two-sided exact sign test conditional on the number of non-ties."""
    n = sum(x != 0 for x in deltas)
    wins = sum(x > 0 for x in deltas)
    tail = sum(math.comb(n, k) for k in range(min(wins, n - wins) + 1))
    return min(Fraction(1), Fraction(2 * tail, 2**n))


def holm(raw):
    ranked = sorted(raw, key=raw.get)
    maximum = Fraction(0)
    result = {}
    for i, arm in enumerate(ranked):
        maximum = max(maximum, raw[arm] * (len(raw) - i))
        result[arm] = min(Fraction(1), maximum)
    return result


def measured_times(row):
    times = row["decode_ms"]
    if len(times) != 6 or not all(math.isfinite(x) and x > 0 for x in times):
        raise ValueError("expected six positive decode times in ms")
    return times[1:]


def median_rate(row):
    return statistics.median(64000 / ms for ms in measured_times(row))


def minimum_repeat_ratio(row, base):
    """Each run emits 64 tokens. Compare the same repeat number in each arm."""
    pairs = zip(measured_times(row), measured_times(base), strict=True)
    return min(reference / candidate for candidate, reference in pairs)


def audit(arms):
    raw, details = {}, {}
    for name, arm in arms.items():
        ref = arm["reference"]
        if ref == name:
            continue
        if arm["precapture"] and arm["decode_graphs"] != [0] * 18:
            raise ValueError(f"{name}: expected 18 zero counts")
        ratios, mismatches = [], []
        for prompt in ("prose", "math", "copy"):
            row = arm["prompts"][prompt]
            base = arms[ref]["prompts"][prompt]
            difference = row["first_difference_0based"]
            if (difference is None) != (row["id_sha256"] == base["id_sha256"]):
                raise ValueError(f"{name}/{prompt}: inconsistent ID digests")
            if difference is not None:
                mismatches.append(f"{prompt}[{difference}]")
            rate = median_rate(row)
            ratio = rate / median_rate(base)
            if round(rate, 3) != row["median_tps"] or round(ratio, 4) != row["ratio"]:
                raise ValueError(f"{name}/{prompt}: invalid timing summary")
            ratios.append(ratio)
        raw[name] = sign_test([ratio - 1 for ratio in ratios])
        details[name] = (ref, ratios, mismatches)
    adjusted = holm(raw)
    return [(name, *details[name], raw[name], adjusted[name]) for name in raw]


if __name__ == "__main__":
    path = Path(__file__).with_name("windows-01119.json")
    data = json.loads(path.read_bytes())
    print("Exploratory sign symmetry only. Fixed prompts, post hoc settings, no randomized order.")
    print("arm ref prose math copy first_difference sign_p Holm_p min_repeat_ratio")
    for arm, ref, ratios, differences, p, adj in audit(data["arms"]):
        minimum = min(
            minimum_repeat_ratio(row, data["arms"][ref]["prompts"][case])
            for case, row in data["arms"][arm]["prompts"].items()
        )
        print(arm, ref, *(f"{x:.4f}" for x in ratios), ",".join(differences) or "-", p, adj, f"{minimum:.4f}")
