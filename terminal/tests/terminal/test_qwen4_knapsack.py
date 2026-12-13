"""Exact byte budgets and rank-weighted expert placement, without a model or GPU."""

from __future__ import annotations

from itertools import product
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import qwen4_knapsack as knapsack  # noqa: E402


def exhaustive(sizes, vram, ram, file_mbps, host_mbps):
    best = 0
    for assignment in product(range(3), repeat=len(sizes)):
        used = [0, 0, 0]
        value = 0
        for i, tier in enumerate(assignment):
            used[tier] += sizes[i]
            value += (file_mbps + host_mbps, host_mbps, 0)[tier] * sizes[i] * (len(sizes) - i)
        if used[0] <= vram and used[1] <= ram:
            best = max(best, value)
    return best


class ExactPlacement(unittest.TestCase):
    def check_result(self, sizes, vram, ram, file_mbps=87, host_mbps=3300):
        args = sizes, vram, ram, file_mbps, host_mbps
        tiers = knapsack.solve(*args)
        self.assertEqual(len(tiers), 3)
        self.assertEqual(sorted(sum(tiers, [])), list(range(len(sizes))))
        self.assertEqual(tiers, [sorted(t) for t in tiers])
        self.assertEqual(tiers, knapsack.solve(*args))
        for tier, capacity in zip(tiers, (vram, ram)):
            self.assertLessEqual(sum(sizes[i] for i in tier), capacity)
        score = sum((len(sizes) - i) * sizes[i] * weight
                    for tier, weight in zip(tiers, (file_mbps + host_mbps, host_mbps))
                    for i in tier)
        self.assertEqual(score, exhaustive(*args), args)
        return tiers

    def test_rank_first_greedy_can_lose_even_if_remaining_experts_fit_in_ram(self):
        sizes = [7, 6, 4, 4, 1, 1, 1]
        self.assertEqual(self.check_result(sizes, 10, 20)[0], [1, 2])

    def test_one_byte_below_a_large_multiple(self):
        unit = (1 << 55) + 1
        self.assertEqual(self.check_result([unit, 2 * unit, unit], 2 * unit - 1, unit)[0], [0])

    def test_coupled_budgets_change_the_optimum(self):
        self.assertEqual(self.check_result([3, 2, 2], 4, 3, 1, 10), [[1, 2], [0], []])
        self.assertEqual(self.check_result([3, 2, 2], 4, 3, 9, 10), [[0], [1], [2]])

    def test_zero_capacity_and_empty_inputs(self):
        for sizes in ([], [5], [7, 2, 4, 7]):
            for vram, ram in ((0, 0), (1, 2), (0, 9), (5, 0), (100, 3)):
                self.check_result(sizes, vram, ram)

    def test_independent_three_way_enumeration(self):
        rng = random.Random(9554)
        for _ in range(120):
            sizes = [rng.randrange(1, 12) for _ in range(rng.randrange(1, 8))]
            unit = rng.choice([1, 256, 8192])
            total = unit * sum(sizes)
            self.check_result([s * unit for s in sizes], rng.randrange(total + 1), rng.randrange(total + 1),
                              rng.randrange(1, 12), rng.randrange(1, 25))

    def test_large_profile_preserves_a_zero_loss_cut(self):
        sizes = [w * 8192 for w in [107, 111, 121, 129, 137, 153, 159, 165] * 1280]
        vram = sum(sizes[:6435])
        ram = sum(sizes[6435:])
        self.assertEqual(knapsack.solve(sizes, vram, ram, 87, 3300),
                         [list(range(6435)), list(range(6435, 10240)), []])

    def test_large_profile_can_replace_a_greedy_prefix_item(self):
        # The smallest value in the fixed prefix is 8*11. Dropping it cannot
        # pay for improving the suffix from 56 to at most 127.
        prefix = 10233
        sizes = [11] * prefix + [7, 6, 4, 4, 1, 1, 1]
        gpu, _, file = knapsack.solve(sizes, 11 * prefix + 10, 20, 87, 3300)
        self.assertEqual(gpu, list(range(prefix)) + [prefix + 1, prefix + 2])
        self.assertEqual(file, [])

    def test_invalid_inputs(self):
        for args in (([1, 0], 4, 3, 1, 2), ([True], 4, 3, 1, 2), ([1], -1, 1, 1, 2),
                     ([1], 3, -1, 1, 2), ([1], 4, 3, 0, 2), ([1], 4, 3, 1, 1.5)):
            with self.assertRaises(ValueError):
                knapsack.solve(*args)

    def test_resource_stop_does_not_return_an_incumbent(self):
        with patch.object(knapsack, "_MAX_STATES", 1):
            with self.assertRaises(TimeoutError):
                knapsack.solve([3, 2, 2], 4, 3, 1, 10)
        with patch.object(knapsack, "_MAX_SECONDS", 0):
            with self.assertRaises(TimeoutError):
                knapsack.solve([1], 1, 0, 1, 10)


if __name__ == "__main__":
    unittest.main()
