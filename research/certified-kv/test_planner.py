from itertools import combinations
from random import Random
import unittest

from planner import Block, choose, resolve


def oracle(blocks, margin, base):
    valid = []
    for size in range(len(blocks) + 1):
        for subset in combinations(blocks, size):
            left = base + sum(b.after if b in subset else b.before for b in blocks)
            if 2 * left < margin:
                valid.append((sum(b.cost for b in subset), len(subset), left))
    return min(valid, default=None)


class PlannerTests(unittest.TestCase):
    def test_note_example_in_hundredths(self):
        blocks = [Block("A", 1, 0, 4224), Block("B", 30, 0, 4224), Block("C", 80, 0, 4224)]
        self.assertEqual(choose(blocks, 120).keys, ("C",))
        self.assertEqual(choose(blocks, 120).bound, 31)
        # Two apparently safe blocks can collectively cause a tie.
        self.assertEqual(len(choose(blocks[:2], 62).keys), 1)
        self.assertEqual(choose(blocks[:2], 63).keys, ())

    def test_byte_cost_and_count_diverge(self):
        blocks = [Block("A", 6, 0, 10), Block("B", 3, 0, 2), Block("C", 3, 0, 3)]
        self.assertEqual(choose(blocks, 13).keys, ("B", "C"))
        self.assertIsNone(choose(blocks, 13, state_limit=1))
        # Fixed-size case must not allocate an error-indexed table.
        huge = [Block(str(i), 10**60, 0, 4224) for i in range(1000)]
        self.assertEqual(choose(huge, 1).cost, 4224000)

    def test_base_residual_and_unknown_bounds(self):
        self.assertIsNone(choose([], 0))
        self.assertIsNone(choose([Block("x", 2, 1, 4)], 4, base=1))
        calls = []
        for blocks in (None, [Block("x", 2, 1, 4)]):
            answer = resolve(blocks, [4, 0], base=1, restore=lambda _: self.fail(),
                             exact=lambda: calls.append(1) or 1)
            self.assertEqual((answer.token, answer.source), (1, "exact"))
        self.assertEqual(calls, [1, 1])

    def test_recompute_margin_after_reload(self):
        # The initial gap of 7 shrinks to 4, exactly twice the residual.
        calls = []
        answer = resolve([Block("A", 5, 0, 4), Block("B", 2, 0, 4)], [7, 0],
                         restore=lambda keys: calls.append(keys) or [4, 0],
                         exact=lambda: calls.append("replay") or 1)
        self.assertEqual(calls, [("A",), "replay"])
        self.assertEqual((answer.token, answer.source), (1, "exact"))

    def test_changed_winner_and_no_read(self):
        repaired = resolve([Block("A", 12, 0, 4)], [8, 1],
                           restore=lambda keys: [0, 9], exact=lambda: self.fail())
        self.assertEqual((repaired.token, repaired.source), (1, "rechecked"))
        cheap = resolve([Block("A", 1, 0, 9)], [4, -5, 1],
                        restore=lambda _: self.fail(), exact=lambda: self.fail())
        self.assertEqual((cheap.token, cheap.source), (0, "preview"))

    def test_malformed_data_never_certifies(self):
        for bad in [-1, 0.1, None, True, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                choose([Block("x", bad, 0, 1)], 3)
            with self.assertRaises(ValueError):
                choose([], bad)
        x = Block("x", 2, 0, 1)
        with self.assertRaises(ValueError):
            choose([x, x], 1)
        for row in [("x", 2, 3, 1), ("", 1, 0, 2)]:
            with self.assertRaises(ValueError):
                Block(*row)
        for bad in ([], [1], [1, 0.0], [1, False]):
            with self.assertRaises(ValueError):
                resolve([], bad, restore=lambda _: self.fail(), exact=lambda: self.fail())
        with self.assertRaises(ValueError):
            resolve([x], [2, 0], restore=lambda _: [9, 0, 1], exact=lambda: self.fail())

    def test_exhaustive_oracle_for_random_instances(self):
        rng = Random(20261213)
        for n in range(9):
            for _ in range(80):
                blocks = []
                for j in range(n):
                    before = rng.randrange(12)
                    blocks.append(Block(str(j), before, rng.randrange(before + 1), rng.randrange(9)))
                base, margin = rng.randrange(5), rng.randrange(2 * sum(b.before for b in blocks) + 12)
                best = oracle(blocks, margin, base)
                point = choose(blocks, margin, base=base)
                self.assertEqual(best, None if point is None else (point.cost, len(point.keys), point.bound))
                if point:
                    self.assertEqual(sum(x.cost for x in blocks if x.key in point.keys), point.cost)
                    self.assertEqual(base + sum(x.after if x.key in point.keys else x.before for x in blocks),
                                     point.bound)
