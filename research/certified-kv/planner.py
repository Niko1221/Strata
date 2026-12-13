"""One greedy decision with externally supplied, joint logit error bounds.

All arithmetic uses integers in a common fixed-point unit. A plan concerns a
fixed margin threshold. A preview's actual margin need not survive a reload.
"""

from dataclasses import dataclass
from heapq import nlargest


@dataclass(frozen=True)
class Block:
    key: str
    before: int
    after: int
    cost: int

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("expected a block ID")
        for value in (self.before, self.after, self.cost):
            _natural(value)
        if self.after > self.before:
            raise ValueError("reload must not increase the assigned bound")

    @property
    def gain(self):
        return self.before - self.after


@dataclass(frozen=True)
class Plan:
    keys: tuple[str, ...]
    cost: int
    bound: int


@dataclass(frozen=True)
class Decision:
    token: int
    source: str
    attempted: Plan | None


def _natural(x):
    if type(x) is not int or x < 0:
        raise ValueError("expected a nonnegative integer")


def choose(blocks, margin, *, base=0, state_limit=4096):
    """Minimize additive cost subject to 2 * joint_bound < margin.

    Break ties by count then residual. Return None if no plan fits or the
    frontier exceeds its limit. No partial solution is used in either case.
    """
    for x in (base, margin, state_limit):
        _natural(x)
    if state_limit == 0:
        raise ValueError("state limit must be positive")
    items = tuple(blocks)
    if not all(isinstance(b, Block) for b in items) or len({b.key for b in items}) != len(items):
        raise ValueError("expected distinct blocks")
    total = base + sum(b.before for b in items)
    required = total - (margin - 1) // 2
    if required <= 0:
        return Plan((), 0, total)
    useful = [b for b in items if b.gain]
    if sum(b.gain for b in useful) < required:
        return None
    if len({b.cost for b in useful}) == 1:
        # Any other choice of the same size removes at most this much error.
        picked = []
        bound = total
        for b in sorted(useful, key=lambda b: (-b.gain, b.key)):
            picked.append(b.key)
            bound -= b.gain
            if 2 * bound < margin:
                return Plan(tuple(picked), len(picked) * b.cost, bound)

    # Capped gain -> (cost, count, remaining bound, IDs). Each item enters
    # at most once. Keep the true residual even above the target gain.
    frontier = {0: (0, 0, total, ())}
    for b in useful:
        options = frontier.copy()
        for gain, (cost, count, bound, keys) in frontier.items():
            if gain == required:
                continue
            target = min(required, gain + b.gain)
            cand = (cost + b.cost, count + 1, bound - b.gain, keys + (b.key,))
            if target not in options or cand < options[target]:
                options[target] = cand
        # A higher gain with no larger (cost, count) dominates a lower one.
        frontier = {}
        best = None
        for gain in sorted(options, reverse=True):
            rank = options[gain][:2]
            if best is None or rank < best:
                frontier[gain] = options[gain]
                best = rank
                if len(frontier) > state_limit:
                    return None
    cost, _, bound, keys = frontier[required]
    return Plan(keys, cost, bound)


def _top_two(scores):
    if len(scores) < 2 or any(type(x) is not int for x in scores):
        raise ValueError("need at least two signed fixed-point logits")
    first, second = nlargest(2, range(len(scores)), key=scores.__getitem__)
    return first, scores[first] - scores[second]


def resolve(blocks, preview, *, restore, exact, base=0, state_limit=4096):
    """Check the actual candidate before emitting a token.

    restore(keys) recomputes *all* scores on the same prefix with those
    blocks restored. exact() replays from the reference and owns tie handling.
    Exceptions from the backend propagate without emitting any token.
    """
    size = len(preview)
    winner, gap = _top_two(preview)
    plan = None
    if blocks is not None and base is not None:
        plan = choose(blocks, gap, base=base, state_limit=state_limit)
    if plan is not None:
        if not plan.keys:
            return Decision(winner, "preview", plan)
        repaired = restore(plan.keys)
        if len(repaired) != size:
            raise ValueError("vocabulary changed")
        winner, gap = _top_two(repaired)
        if gap > 2 * plan.bound:
            return Decision(winner, "rechecked", plan)
    token = exact()
    if type(token) is not int or not 0 <= token < size:
        raise ValueError("invalid reference token")
    return Decision(token, "exact", plan)
