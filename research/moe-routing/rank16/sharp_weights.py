"""Exact finite audits of the corrected top-16 router. Standard library only."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import comb
import json


def require(condition):
    if not condition:
        raise ValueError("router inequality violated")


def direction(weights, signs, top):
    """One-sided derivative norm for logits with exponentials proportional to weights."""
    # Sort tied logits by the directional change, then by ID.
    order = sorted(range(len(weights)), key=lambda i: (-weights[i], -signs[i], i))
    active = order[:top]
    d = sum(weights[i] for i in active)
    a = sum(weights[i] * signs[i] for i in active)
    return Q(sum(w * abs(d * s - a) for s, w in zip(signs, weights)), d * d)


def envelope(limit):
    count = equal = 0
    for d in range(1, limit + 1):
        for a in range((d + 1) // 2, d + 1):
            b = d - a
            for m in range(d + 1):
                gap = 9 * d * d - 16 * a * b - 8 * a * m
                require(gap == (a - 3 * b) ** 2 + 8 * a * (d - m))
                require(gap >= 0 and (gap == 0) == (a == 3 * b and m == d))
                equal += gap == 0
                count += 1
    return {"denominators": limit, "triples": count, "tight": equal}


def flat():
    masses = (1,) * 16
    standard, corrected = Counter(), Counter()
    maximizers = Counter()
    for v in product((-1, 1), repeat=16):
        a = direction(masses, v, 16)
        b = direction(masses, v, 8)
        m = v.count(1)
        require(b == (Q(m * (12 - m), 16) if m <= 8 else Q(16 - m, 4)))
        if b == Q(9, 4):
            maximizers[m] += 1
            require(direction(masses, tuple(-x for x in v), 8) == Q(3, 2))
        standard[a] += 1
        corrected[b] += 1
    require(max(standard) == 1 and max(corrected) == Q(9, 4))
    require(maximizers == {6: comb(16, 6)})
    require(standard[1] == comb(16, 8) and corrected[Q(9, 4)] == comb(16, 6))
    # Logits of the top eight stay at 0. The tail goes from -log(2)
    # to -log(4). Every scalar expert returns 1 throughout.
    require(Q(8 + 8 * Q(1, 2), 8) == Q(3, 2))
    require(Q(8 + 8 * Q(1, 4), 8) == Q(5, 4))
    return {"directions": sum(standard.values()),
            "max_plain": str(max(standard)), "max_corrected": str(max(corrected)),
            "maximizers_plain": standard[1], "maximizers_corrected": corrected[Q(9, 4)],
            "positive_signs_at_maximum": 6, "opposite_direction_norm": "3/2"}


if __name__ == "__main__":
    print(json.dumps({"equal_logits": flat(), "scalar_envelope": envelope(128)},
                     sort_keys=True, indent=2))
