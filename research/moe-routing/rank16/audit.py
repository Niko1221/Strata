"""Exact finite audits of a one-layer, two-score rank-16 intervention.

No GPU, probabilities sampled from a model or external packages are used.
Run with python -I -B audit.py. Outputs canonical UTF-8 JSON on stdout.
"""
from fractions import Fraction
from itertools import combinations_with_replacement, product
import json


def require(ok):
    if not ok:
        raise ValueError("counterexample or broken precondition")


def rows(limit):
    for ascending in combinations_with_replacement(range(limit + 1), 16):
        if ascending[-1]:
            yield ascending[::-1]


def gap(weights, experts, shared, denominator, kept):
    """Integer weights represent probabilities up to a common positive scale."""
    require(len(weights) == len(experts) == 16)
    require(type(denominator) is int and type(kept) is int)
    require(all(type(x) is int for x in weights))
    require(all(type(x) in (int, Fraction) for x in (*experts, shared)))
    require(all(a >= b >= 0 for a, b in zip(weights, weights[1:])))
    require(weights[0] > 0 and 0 < kept <= 16 and 0 < denominator <= 16)
    return shared + Fraction(sum(weights[i] * experts[i] for i in range(kept)),
                             sum(weights[:denominator]))


def examples():
    weights = tuple(range(16, 0, -1))
    # Contribution is a signed difference of the first and second scores.
    experts = (1,) * 8 + (0,) * 7 + (-101,)
    vals = {name: gap(weights, experts, 0, divisor, kept)
            for name, divisor, kept in [
                ("stock", 8, 8), ("plain", 16, 16), ("corrected", 8, 16),
                ("plain_muted", 16, 15), ("corrected_muted", 8, 15),
                ("renormalized_15", 15, 15)]}
    require(vals == {"stock": 1, "plain": Fraction(-1, 136),
                     "corrected": Fraction(-1, 100),
                     "plain_muted": Fraction(25, 34), "corrected_muted": 1,
                     "renormalized_15": Fraction(20, 27)})
    reverse = tuple(-x for x in experts)
    require(all(gap(weights, reverse, 0, d, k) == -vals[t] for t, d, k in [
        ("stock", 8, 8), ("plain", 16, 16), ("corrected", 8, 16)]))
    # Common positive scaling of the routed part can change the winner
    # when the shared part stays fixed. All 16 contributions are identical.
    same = (1,) * 16
    shared = Fraction(-3, 2)
    plain = gap(same, same, shared, 16, 16)
    corrected = gap(same, same, shared, 8, 16)
    require(plain == Fraction(-1, 2) and corrected == Fraction(1, 2))
    return {"strict_ranks": {k: str(v) for k, v in vals.items()},
            "shared_term": {"plain": str(plain), "corrected": str(corrected)}}


def audit():
    limits = {"plain": 16, "corrected": 8}
    n = muted = checks = positive = ties = flips = skipped = 0
    maxima = {name: Fraction() for name in limits}
    for weights in rows(4):
        n += 1
        a, b, last = sum(weights[:8]), sum(weights), weights[-1]
        require(0 < a <= b <= 2 * a)
        require(all(Fraction(p, b) * Fraction(b, a) == Fraction(p, a)
                    for p in set(weights)))
        if not last:
            skipped += 1
            continue
        positive += 1
        for name, length in limits.items():
            divisor = sum(weights[:length])
            require(length * last <= divisor)
            maxima[name] = max(maxima[name], Fraction(last, divisor))
            # Muted score margin g / divisor > 0. Unmute two integer
            # score contributions x, y independently in [-2, 2].
            for g, x, y in product(range(1, 18), range(-2, 3), range(-2, 3)):
                muted += 1
                full = g + last * (x - y)
                ties += full == 0
                flips += full < 0
                if g > 4 * last:
                    checks += 1
                    require(full > 0)
            # The worst corner always gives a tie at the boundary.
            require(4 * last + last * (-2 - 2) == 0)
    require(maxima == {name: Fraction(1, k) for name, k in limits.items()})
    require(0 < checks < muted and ties and flips)
    return {"schema": 1, "weight_grid": [0, 4], "nonzero_ordered_rows": n,
            "positive_rank_16_rows": positive, "zero_rank_16_rows": skipped,
            "max_coefficients": {k: str(v) for k, v in maxima.items()},
            "margin_grid": [1, 17], "coordinate_grid": [-2, 2],
            "interventions": muted, "strict_certificates": checks,
            "violations_among_certificates": 0, "ties": ties,
            "reversals": flips, "examples": examples()}


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, indent=2))
