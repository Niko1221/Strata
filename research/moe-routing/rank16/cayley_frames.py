"""Exact 2D passive frame checks for the QSA time vector. No inference code."""
from fractions import Fraction as Q
from itertools import product
import json


def need(ok):
    if not ok:
        raise ValueError("frame check failed")


def rot(x):
    # (I + xJ)(I - xJ)^(-1), J u = (-u[1], u[0]).
    d = 1 + x * x
    c, s = Q(1 - x * x, d), Q(2 * x, d)
    return ((c, -s), (s, c))


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def mv(a, x):
    return tuple(dot(row, x) for row in a)


def sub(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def mul(a, b):
    return tuple(tuple(dot(row, col) for col in zip(*b)) for row in a)


def trans(a):
    return tuple(zip(*a))


def check_frames():
    frames = [rot(Q(i, 2)) for i in range(-4, 5)]
    identity = rot(0)
    for a in frames:
        need(mul(a, trans(a)) == identity)
    for a, b, c in product(frames, repeat=3):
        need(mul(mul(c, trans(b)), mul(b, trans(a))) == mul(c, trans(a)))
    count = wrong = 0
    # Each pair has its own old and new frame, a valid key and a common history.
    samples = [(0, 0), (1, 0), (0, 1), (-1, 0), (3, -4)]
    for s, t in product(frames, repeat=2):
        p = mul(t, trans(s))
        for old, new in product(samples, repeat=2):
            os, nt = mv(s, old), mv(t, new)
            delta = sub(nt, mv(p, os))
            base = sub(new, old)
            need(delta == mv(t, base))
            need(dot(delta, delta) == dot(base, base))
            for key in samples:
                kt = mv(t, key)
                need(kt == mv(p, mv(s, key)))
                need(dot(delta, kt) == dot(base, key))
                need(dot(mv(p, os), kt) == dot(old, key))
                wrong += dot(sub(nt, os), kt) != dot(base, key)
                count += 1
    need(count == 10125 and wrong > 0)
    return count, wrong


def counterexamples():
    # An active rotation with a physically fixed key. Reusing the old bound
    # with only the rotated query loses an actual hit.
    prev = (1, 0)
    key = current = (0, 1)
    rot90 = rot(1)
    old = dot(prev, key)
    partial = old + max(0, dot(sub(current, mv(rot90, prev)), key))
    actual = dot(current, key)
    original = old + max(0, dot(sub(current, prev), key))
    need(partial == 0 and partial < Q(1, 2) < actual == original == 1)
    # Parameter addition does not in general compose Cayley rotations.
    need(mul(rot(Q(1, 2)), rot(Q(1, 2))) != rot(1))
    signed = rot(Q(1, 2))
    mixing = tuple(tuple(v * v for v in row) for row in signed)
    need(any(x < 0 for row in signed for x in row))
    need(all(sum(row) == 1 for row in mixing + trans(mixing)))
    need(mul(mixing, trans(mixing)) != rot(0))
    a = ((2, 0), (0, 1))
    b = ((Q(1, 2), 0), (0, 1))
    need(mul(trans(a), b) == rot(0) and a != b)
    need(dot(mv(a, prev), mv(a, prev)) == 4)
    need(dot(mv(a, prev), mv(b, prev)) == 1)
    return {"unsafe_bound": int(partial), "actual": actual,
            "threshold": "1/2", "orthostochastic_norm_squared": str(dot(mixing[0], mixing[0]))}


if __name__ == "__main__":
    n, bad = check_frames()
    print(json.dumps(dict(frame_cases=n, transported_mismatches=0,
                          raw_mismatches=bad, controls=counterexamples()), sort_keys=True))
