"""Exact integer expert placement for a fixed ranking and two byte budgets.

A solve either proves the best rank-weighted transfer score or raises
TimeoutError. It does not estimate the ranking or measure inference time.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from math import gcd
from time import monotonic

_MAX_SECONDS = 4.0
_MAX_STATES = 65_536
_MAX_ITEMS = 65_536
_MAX_CLASSES = 32
_MAX_COUPLED_ITEMS = 256


def _check(deadline: float, count: int = 0) -> None:
    if count > _MAX_STATES or monotonic() >= deadline:
        raise TimeoutError("No exact expert placement within the search limits")


def _options(indices: list[int], size: int, cut: int, limit: int) -> dict[int, int]:
    """Map changes from the greedy prefix count to their reduced costs."""
    pos = bisect_left(indices, cut)
    choices = {0: 0}
    for sign, start, stop in ((-1, pos - 1, -1), (1, pos, len(indices))):
        penalty = 0
        for count, j in enumerate(range(start, stop, sign), 1):
            penalty += abs(indices[j] - cut) * size
            if penalty >= limit:
                break
            choices[sign * count] = penalty
    return choices


def _single(weights: list[int], capacity: int, deadline: float) -> set[int]:
    """Maximize sum((n-i)*w_i) in one tier by deviations from the fractional cut."""
    n = len(weights)
    slack = capacity
    for cut, w in enumerate(weights):
        if w > slack:
            break
        slack -= w
    else:
        return set(range(n))
    if not slack or capacity < min(weights):
        return set(range(cut))

    # The fractional optimum has density price n-cut on the unused slack.
    # For any packing its loss from that upper bound is exactly
    #   price * unused + sum(w_i * abs(i-cut) for each flipped decision).
    # The integral prefix already achieves loss price*slack. Larger losses
    # can be discarded, even before considering the remaining groups.
    price = n - cut
    limit = price * slack
    groups: dict[int, list[int]] = defaultdict(list)
    for i, w in enumerate(weights):
        groups[w].append(i)

    # For each size the best k items are its first k in rank order.
    # A swap to an earlier item of the same size never changes capacity.
    active = []
    for w, indices in groups.items():
        costs = _options(indices, w, cut, limit)
        if len(costs) > 1:
            active.append((w, costs))
            if len(active) > _MAX_CLASSES:
                raise TimeoutError("Too many distinct sizes near the fractional cut")
    if not active:
        return set(range(cut))
    active.sort(key=lambda pair: len(pair[1]))

    # At a fixed byte delta only the least penalty matters. Do not prune
    # temporary overfills since later groups may give bytes back.
    states = {0: (0, ())}
    for w, costs in active[:-1]:
        new = {}
        for used, (paid, path) in states.items():
            _check(deadline, len(new))
            for delta, cost in costs.items():
                penalty = paid + cost
                if penalty >= limit:
                    continue
                key = used + delta * w
                if key not in new or penalty < new[key][0]:
                    new[key] = (penalty, path + (delta,))
                    if len(new) > _MAX_STATES:
                        _check(deadline, len(new))
        _check(deadline, len(new))
        states = new

    # For the final size take the largest feasible prefix. Every additional
    # item has positive value and the retained counts form an interval.
    w, costs = active[-1]
    largest = max(costs)
    best = (0,) * len(active)
    for used, (paid, path) in states.items():
        delta = min(largest, (slack - used) // w)
        if delta not in costs:
            continue
        loss = paid + costs[delta] + price * (slack - used - delta * w)
        if loss < limit:
            best = path + (delta,)
            limit = loss
    chosen = set(range(cut))
    for (w, _), delta in zip(active, best):
        indices = groups[w]
        pos = bisect_left(indices, cut)
        if delta < 0:
            chosen.difference_update(indices[pos + delta:pos])
        else:
            chosen.update(indices[pos:pos + delta])
    return chosen


def _coupled(weights: list[int], vram: int, ram: int, file_mbps: int, host_mbps: int,
             deadline: float) -> tuple[set[int], set[int]]:
    """Exact two-dimensional DP when the two independent bounds do not meet."""
    if len(weights) > _MAX_COUPLED_ITEMS:
        raise TimeoutError("Coupled expert budgets exceed the exact search limit")
    # Key both used capacities. Two bits per item record its tier.
    states = {(0, 0): (0, 0)}
    for i, w in enumerate(weights):
        value = w * (len(weights) - i)
        new = states.copy()  # file
        for j, ((g, r), (score, path)) in enumerate(states.items()):
            if j % 256 == 0:
                _check(deadline, len(new))
            for a, b, rate, tier in ((g + w, r, file_mbps + host_mbps, 1), (g, r + w, host_mbps, 2)):
                if a > vram or b > ram:
                    continue
                candidate = score + value * rate
                if (a, b) not in new or candidate > new[a, b][0]:
                    new[a, b] = candidate, path | (tier << (2 * i))
                    if len(new) > _MAX_STATES:
                        _check(deadline, len(new))
        _check(deadline, len(new))
        states = new
    _, path = max(states.values())
    return ({i for i in range(len(weights)) if path & (1 << (2 * i))},
            {i for i in range(len(weights)) if path & (2 << (2 * i))})


def solve(sizes: list[int], vram: int, ram: int, file_mbps: int, host_mbps: int) -> list[list[int]]:
    """Return original indices in GPU, RAM and file tiers, preserving rank within each.

    With p_i = (n-i) * sizes[i], maximize (F+H)*sum_GPU p_i + H*sum_RAM p_i.
    F and H are positive integer transfer rates. Each item uses its effective
    integer byte size in either tier. The two capacities may be zero.
    """
    deadline = monotonic() + _MAX_SECONDS
    if any(type(x) is not int or x < 0 for x in (vram, ram)):
        raise ValueError("Expected nonnegative integer capacities")
    if any(type(x) is not int or x <= 0 for x in (file_mbps, host_mbps)):
        raise ValueError("Expected positive integer transfer rates")
    if len(sizes) > _MAX_ITEMS:
        raise TimeoutError("Too many experts for the exact search")
    if any(type(x) is not int or x <= 0 for x in sizes):
        raise ValueError("Expected positive integer expert sizes")
    if not sizes:
        return [[], [], []]
    unit = gcd(*sizes)
    weights = [w // unit for w in sizes]
    vram, ram = vram // unit, ram // unit
    _check(deadline)

    # F*p(G) + H*p(G union R) is bounded by the sum of two one-tier
    # maxima. If the optima nest and the difference fits, equality proves
    # optimality. This includes placing every non-GPU item in RAM.
    gpu = _single(weights, vram, deadline)
    union = _single(weights, vram + ram, deadline)
    host = union - gpu
    if not gpu <= union or sum(weights[i] for i in host) > ram:
        gpu, host = _coupled(weights, vram, ram, file_mbps, host_mbps, deadline)
    _check(deadline)
    return [sorted(gpu), sorted(host), [i for i in range(len(weights)) if i not in gpu and i not in host]]
