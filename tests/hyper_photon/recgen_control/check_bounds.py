"""Exhaustive finite challenge to the conditional state bound.

Run with Python 3.10+ and no packages. No model hierarchy is assumed.
An in-scope violation exits 1 at the first witness. Exit 2 indicates a
broken test setup or a missed negative control. Deliberately violating
the gain or refresh hypothesis tests the detector, not the theorem.
"""
from fractions import Fraction
from itertools import product
import json
import sys

N, D = 3, 256
PERIODS = (1, 2, 3)
SIGNS = (-1, 0, 1)
MAPS = ("translate", "rotate", "fold")
TICK = Fraction(1, D)


def advance(name, state):
    """All three maps are nonexpansive in the maximum norm, in integer ticks."""
    x, y = state
    if name == "translate":
        return x + 1, y - 1
    if name == "rotate":
        return -y, x
    if name == "fold":
        return abs(x), min(x, y)
    raise ValueError("Unknown map")


def perturb(state, sign):
    return state[0] + sign, state[1] - sign


def distance(a, b):
    return Fraction(max(abs(a[0] - b[0]), abs(a[1] - b[1])), D)


class Violation(Exception):
    """A measured distance or prefix envelope exceeded the proposed bound."""


def check_le(left, right, witness):
    if left > right:
        raise Violation(dict(witness, left=str(left), right=str(right)))


def trajectory(k, maps, noise, offsets):
    """Refresh from the exact joint reference plus a signed boundary error."""
    reference = (0, 0)
    eta = max(map(abs, offsets)) * TICK
    delta = max(map(abs, noise)) * TICK
    ceiling = eta + k * delta
    witness = dict(period=k, maps=maps, noise=noise, offsets=offsets)
    for i, (name, sign) in enumerate(zip(maps, noise)):
        if i % k == 0:
            state = perturb(reference, offsets[i // k])
            if distance(state, reference) > eta:
                raise ValueError("Boundary error exceeded eta")
            prefix = eta
        same_input = advance(name, state)
        next_reference = advance(name, reference)
        if distance(same_input, next_reference) > distance(state, reference):
            raise ValueError("A map amplified the state error")
        state = perturb(same_input, sign)
        reference = next_reference
        local = distance(state, same_input)
        if local != abs(sign) * TICK or local > delta:
            raise ValueError("Inconsistent local residual")
        prefix += local
        witness["updates"] = i + 1
        check_le(distance(state, reference), prefix, witness)
        check_le(prefix, ceiling, witness)


def expect_rejection(value, invalid_bound, reason):
    """Exercise the same comparison on an intentionally invalid claim."""
    try:
        check_le(value, invalid_bound, {"violated_assumption": reason})
    except Violation as exc:
        return exc.args[0]
    raise ValueError(f"Detector missed negative control: {reason}")


def controls():
    # F(x) = 2x with a one-tick injection. The valid L=2 envelope is geometric.
    state = (0, 0)
    for n in range(1, N + 1):
        state = perturb((2 * state[0], 2 * state[1]), 1)
        observed = distance(state, (0, 0))
        check_le(observed, (2**n - 1) * TICK, {"gain": 2, "updates": n})
    gain = expect_rejection(observed, N * TICK, "L=2 exceeds 1")

    # K=2. Repeating only the second transition exactly leaves the first
    # perturbation in the state. Two further updates add two more ticks.
    ref = state = (0, 0)
    for n in range(1, 5):
        ref = advance("translate", ref)
        exact_from_approx = advance("translate", state)
        state = perturb(exact_from_approx, 1)
        if n == 2:
            state = exact_from_approx
            retained = distance(state, ref)
    observed = distance(state, ref)
    if retained != TICK:
        raise ValueError("Invalid partial-refresh setup")
    check_le(observed, retained + 2 * TICK, {"period": 2, "eta": str(retained)})
    refresh = expect_rejection(observed, 2 * TICK, "Last-only refresh leaves nonzero eta")
    return [gain, refresh]


def run():
    counts = {}
    for k in PERIODS:
        boundaries = (N + k - 1) // k
        count = 0
        for maps, noise, offsets in product(
            product(MAPS, repeat=N), product(SIGNS, repeat=N), product(SIGNS, repeat=boundaries)
        ):
            trajectory(k, maps, noise, offsets)
            count += 1
        if count != len(MAPS)**N * len(SIGNS)**(N + boundaries):
            raise ValueError("Incomplete enumeration")
        counts[k] = count
    return {
        "status": "pass", "ticks_per_unit": D, "updates_per_trajectory": N,
        "trajectories_by_period": counts, "trajectories": sum(counts.values()),
        "updates": N * sum(counts.values()), "counterexamples": 0,
        "out_of_scope_controls_detected": controls(),
    }


def main():
    try:
        result = run()
    except Violation as exc:
        print(json.dumps({"status": "counterexample", "witness": exc.args[0]}))
        return 1
    except ValueError as exc:
        print(json.dumps({"status": "invalid_test", "reason": str(exc)}))
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
