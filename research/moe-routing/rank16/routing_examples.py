"""Exact examples for ROUTING.md. No tensor data or random draws."""
from fractions import Fraction as F
from itertools import product
import json


def check(x):
    if not x:
        raise ValueError("failed routed-mixture check")


def winner(a, b):
    check(a != b)
    return 1 if a > b else 2


def flip(eps, denominator):
    # Sixteen identical scores above any lower fallback score. The
    # common softmax probability cancels from each selected coefficient.
    weight = F(1, denominator)
    v = 2 * eps * denominator
    muted = -eps
    full = muted + weight * v
    head = ((1, 0), (0, 1))
    return [winner(*head[winner(0, x) - 1]) for x in (full, muted)]


def same_local_winner():
    x, y, last = F(495, 1000), F(4, 10), F(1, 100)
    check(15 * F(66, 1000) + last == 1)
    paths = []
    for z in (x + last, x):
        check(z - y > 2 * last)
        router = winner(z, F(5, 4) * y)
        paths.append([winner(z, y), router, winner(z, y + int(router == 2))])
    check(paths == [[1, 1, 1], [1, 2, 2]])
    return paths


def ordered(p, k):
    return set(sorted(range(len(p)), key=lambda i: (-p[i], i))[:k])


def mixture(p, v, selected):
    return sum(p[i] * v[i] for i in selected) / sum(sorted(p, reverse=True)[:8])


def audit_swaps():
    # Fixed 7 high masses, 2 competitors, 7 lower masses, 1 excluded.
    # The 8th expert changes. The identities in the top 16 stay fixed.
    seen = 0
    for a, b, c, d in product(range(2, 7), repeat=4):
        if not (a > b and c < d):
            continue
        def probabilities(x, y):
            raw = [8] * 7 + [x, y] + [1] * 7 + [0]
            return tuple(F(v, sum(raw)) for v in raw)
        p, q = probabilities(a, b), probabilities(c, d)
        selected = ordered(p, 16)
        check(ordered(q, 16) == selected and ordered(p, 8) != ordered(q, 8))
        dp, dq = (sum(sorted(r, reverse=True)[:8]) for r in (p, q))
        change = [abs(x - y) for x, y in zip(p, q)]
        l1 = sum(change)
        check(abs(dp - dq) <= min(8 * max(change), l1 / 2))
        check(min(dp, dq) >= F(8, len(p)))
        for x, y in product((-2, 0, 2), repeat=2):
            w = [1] * 7 + [x, y] + [-1] * 7 + [0]
            v = w.copy()
            v[7] += F(1, 7)
            B = max(abs(w[i]) for i in selected)
            error = max(abs(v[i] - w[i]) for i in selected)
            bound = 2 * error + B * (sum(change[i] for i in selected) + 2 * abs(dp - dq)) / dp
            check(abs(mixture(p, v, selected) - mixture(q, w, selected)) <= bound)
            check(bound <= 2 * error + F(len(p) * B, 4) * l1)
            seen += 1
    check(seen == 900)
    return seen


if __name__ == "__main__":
    count = 0
    for den, power in product((8, 16), (1, 16, 32, 128, 512, 1024)):
        check(flip(F(1, 2**power), den) == [2, 1])
        count += 1
    print(json.dumps({"scalar_flips": count, "local_router_final": same_local_winner(),
                      "top_eight_swaps_checked": audit_swaps()}, sort_keys=True))
