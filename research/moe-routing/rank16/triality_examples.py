"""Rational Cayley examples. No analytic zeta or inference claims."""
from fractions import Fraction as Q
from itertools import product
import json


def require(ok):
    if not ok:
        raise ValueError("an exact identity failed")


def unit(i):
    return tuple(int(j == i) for j in range(8))


def multiplication():
    # Orientation of research/inkling-bonsai2/spin8_clifford.py.
    table = {}
    for i in range(8):
        table[i, 0] = table[0, i] = (i, 1)
        if i:
            table[i, i] = (0, -1)
    for a, b, c in [(1, 2, 3), (1, 4, 5), (1, 7, 6), (2, 4, 6),
                    (2, 5, 7), (3, 4, 7), (3, 6, 5)]:
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            table[i, j] = (k, 1)
            table[j, i] = (k, -1)
    require(len(table) == 64)
    return table


TABLE = multiplication()


def oct_product(x, y):
    out = [0] * 8
    for i, a in enumerate(x):
        for j, b in enumerate(y):
            if a and b:
                k, sign = TABLE[i, j]
                out[k] += a * b * sign
    return tuple(out)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def cayley_axis(i, t):
    # (1 + t e_i) (1 - t e_i)^(-1)
    den = 1 + t * t
    return tuple(Q(1 - t * t, den) * x + Q(2 * t, den) * y
                 for x, y in zip(unit(0), unit(i), strict=True))


def check_triples():
    basis = [unit(i) for i in range(8)]
    n = 0
    for i, t in product(range(1, 8), map(Q, ("-1", "-1/2", "0", "1/2", "1"))):
        a = cayley_axis(i, t)
        left = [oct_product(a, x) for x in basis]
        right = [oct_product(x, a) for x in basis]
        both = [oct_product(x, a) for x in left]
        for j, k in product(range(8), repeat=2):
            for transform in (left, right, both):
                require(dot(transform[j], transform[k]) == (j == k))
            ij = oct_product(left[j], right[k])
            original = oct_product(basis[j], basis[k])
            for h in range(8):
                require(dot(ij, both[h]) == original[h])
                n += 1
    a, x = cayley_axis(1, Q(1)), unit(2)
    mismatch = dot(oct_product(a, x), oct_product(x, a))
    require(dot(x, x) == 1 and mismatch == -1)
    return {"trilinear_entries": n, "mixed_views_inner_product": int(mismatch)}


def shifted_spectral_examples():
    # Generic rational pairs, not approximations to zeros.
    n = 0
    for a, y in product((Q(i, 16) for i in range(-7, 8)), range(-20, 21)):
        d = (1 - a)**2 + y**2
        real = (1 - a*a - y*y) / d
        imag = 2 * y / d
        norm2 = real**2 + imag**2
        require((norm2 - 1) * d == 4 * a)
        require((norm2 == 1) == (a == 0))
        n += 1
    return n


if __name__ == "__main__":
    print(json.dumps({**check_triples(), "rational_spectral_pairs": shifted_spectral_examples()},
                     sort_keys=True))
