"""Exact checks for a synthetic causal graph and three local streams.

The mask describes allowed paths, including edges whose weight can be zero.
All matrix arithmetic uses integers or fractions. No timing data is collected.
"""
from collections import Counter
from fractions import Fraction
from itertools import permutations, product
import json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def columns(matrix):
    return tuple(map(sum, zip(*matrix, strict=True)))


def walk(mask, layer, position):
    """Trace backwards from the target, yielding paths in input-to-output order."""
    if layer == 0:
        yield (position,)
        return
    for source in mask[position]:
        for prefix in walk(mask, layer - 1, source):
            yield prefix + (position,)


def check_paths(mask):
    paths = sorted(walk(mask, 3, 6))
    # Independent forward enumeration over every possible input triple.
    forward = [p + (6,) for p in product(range(9), repeat=3)
               if all(0 <= b - a <= 2 for a, b in zip(p, p[1:] + (6,), strict=True))]
    require(paths == forward and len(paths) == 27, "Incorrect causal path enumeration")
    inputs = Counter(p[0] for p in paths)
    counts = [inputs[i] for i in sorted(inputs)]
    require(sorted(inputs) == list(range(7)), "Unexpected input positions")
    require(counts == [1, 3, 6, 7, 6, 3, 1], "Incorrect path multiplicities")
    example = (1, 3, 5, 6)
    require(example in paths, "Missing illustrated path")
    return {"count": len(paths), "input_positions": sorted(inputs),
            "input_multiplicities": counts, "example": list(example)}


def check_attention(mask):
    # Different positive scores induce different probabilities on the same
    # causal edges. Setting some scores to zero can reduce the active support.
    def normalize(score):
        result = []
        for i, allowed in enumerate(mask):
            row = [score(i, j) if j in allowed else 0 for j in range(9)]
            total = sum(row)
            require(total > 0 and min(row) >= 0, "Invalid attention weights")
            result.append(tuple(Fraction(v, total) for v in row))
        return result

    uniform = normalize(lambda i, j: 1)
    skewed = normalize(lambda i, j: j + 1)
    diagonal = normalize(lambda i, j: int(i == j))
    require(all(uniform[i][j] == Fraction(1, min(i + 1, 3)) for i in range(9) for j in mask[i]),
            "Unequal attention weights within a causal window")
    require(uniform != skewed, "Reweighting had no effect")
    for matrix in (uniform, skewed, diagonal):
        require(all(sum(row) == 1 for row in matrix), "Attention row mass changed")
        active = tuple(tuple(j for j, v in enumerate(row) if v) for row in matrix)
        if matrix is diagonal:
            require(list(walk(active, 3, 6)) == [(6, 6, 6, 6)], "Incorrect diagonal support")
        else:
            require(active == mask, "Positive weights changed the causal mask")
    sums = columns(uniform)
    require(sums == (Fraction(11, 6), Fraction(7, 6), 1, 1, 1, 1, 1, Fraction(2, 3), Fraction(1, 3)),
            "Unexpected attention column sums")
    return {"column_sums": list(map(str, sums)), "row_stochastic": True,
            "doubly_stochastic": False, "diagonal_active_paths": 1}


def check_streams():
    # The residual for stream a carries (i,a) to the same (i,a). The local
    # mixer may change stream indices, but never the token position.
    streams = range(3)
    edges = [(i, a, j, b) for i, a, j, b in product(range(9), streams, range(9), streams)
             if i == j and a == b]
    require(edges == [(i, a, i, a) for i in range(9) for a in streams], "Nonlocal residual")
    p = tuple(tuple((int(a == b) + Fraction(1, 3)) / 2 for b in streams) for a in streams)
    require(tuple(tuple(6 * v for v in row) for row in p) == ((4, 1, 1), (1, 4, 1), (1, 1, 4)),
            "Unexpected stream coefficients")
    require(min(map(min, p)) >= 0 and tuple(map(sum, p)) == columns(p) == (1, 1, 1),
            "Mixer is not doubly stochastic")
    x = (0, 3, 6)
    y = tuple(sum(row[a] * x[a] for a in streams) for row in p)
    require(y == (Fraction(3, 2), 3, Fraction(9, 2)) and sum(y) == sum(x), "Incorrect stream output")
    mean = Fraction(sum(x), 3)
    require(all(2 * (y[a] - mean) == x[a] - mean for a in streams), "Incorrect centered deviations")
    # Permutations preserve the norm of this nonconstant centered vector.
    energy = sum((v - mean) ** 2 for v in x)
    tested = 0
    for order in permutations(streams):
        perm = tuple(tuple(int(b == order[a]) for b in streams) for a in streams)
        z = tuple(sum(row[a] * x[a] for a in streams) for row in perm)
        require(tuple(map(sum, perm)) == columns(perm) == (1, 1, 1), "Invalid permutation")
        require(sum((v - mean) ** 2 for v in z) == energy == 18, "Permutation changed the norm")
        tested += 1
    require(tested == 6, "Incomplete permutation enumeration")
    return {"output": list(map(str, y)), "mean": str(mean), "deviation_factor": "1/2",
            "residual_edges_per_layer": len(edges), "norm_preserving_permutations": tested}


def check_triangular():
    # Each entry is a multiple of 1/6. No entry of a nonnegative stochastic
    # matrix can exceed one, so the grid includes every possible candidate.
    examined = row_stochastic = 0
    accepted = []
    for a, b, c, d, e, f in product(range(7), repeat=6):
        examined += 1
        if a == b + c == d + e + f == 6:
            row_stochastic += 1
            if a + b + d == c + e == f == 6:
                accepted.append((a, b, c, d, e, f))
    require((examined, row_stochastic) == (117649, 196), "Incomplete triangular enumeration")
    require(accepted == [(6, 0, 6, 0, 0, 6)], "Expected only the identity matrix")
    return {"denominator": 6, "examined": examined, "row_stochastic": row_stochastic,
            "doubly_stochastic": len(accepted), "identity_only": True}


def run():
    mask = tuple(tuple(range(max(0, i - 2), i + 1)) for i in range(9))
    require(all((j in mask[i]) == (i - j in (0, 1, 2)) for i, j in product(range(9), repeat=2)),
            "Incorrect causal mask")
    return {"status": "pass", "tokens": 9, "layers": 3, "target": [3, 6],
            "paths": check_paths(mask), "attention": check_attention(mask),
            "streams": check_streams(), "triangular": check_triangular()}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
