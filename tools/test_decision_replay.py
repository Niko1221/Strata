"""Compare selected cases with independent exhaustive oracles. No weights or hardware."""
import itertools
import random
import sys
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "bench"))
from decision_replay import select_inputs, distinguishable, load_counts, read_routes, screen  # noqa: E402


def cases(n):
    return tuple(max(n * p // 256, int(floor and p > 0 and n >= 2))
                 for floor in (False, True) for p in range(257))


class Selection(unittest.TestCase):
    def test_only_compare_each_model_with_its_own_baseline(self):
        # One row separates both baselines from their candidates. A second
        # row is needed only to tell the two candidates apart.
        rows = {3: (0, 1, 0, 1), 5: (0, 1, 0, 0)}
        self.assertEqual(len(select_inputs(rows)), 2)
        self.assertEqual(select_inputs(rows, pairs=[(0, 1), (2, 3)]), (3,))
        self.assertEqual(select_inputs(rows, pairs=[(0, 2)]), ())
        with self.assertRaises(ValueError):
            select_inputs(rows, pairs=[(-1, 1)])

    def test_minimum_one_and_unseen_misses(self):
        rows = {n: cases(n) for n in range(18)}
        plain = {n: v[:257] for n, v in rows.items()}
        old = select_inputs(plain)
        new = select_inputs(rows)
        self.assertEqual((len(old), len(new)), (9, 10))
        self.assertEqual(distinguishable(rows, old), 129600)
        self.assertEqual(distinguishable(rows, new), 129989)
        self.assertEqual(distinguishable(rows, rows), 129989)
        rows[18] = cases(18)
        self.assertLess(distinguishable(rows, new), distinguishable(rows, rows))
        self.assertEqual(distinguishable(rows, select_inputs(rows)), distinguishable(rows, rows))

    def test_unseen_mutation(self):
        rows = {n: cases(n) for n in range(18)}
        stale = select_inputs(rows)
        # A change to the 30% path only when there are three misses.
        mutated = {n: v + (v[77] + int(n == 3),) for n, v in rows.items()}
        self.assertLess(distinguishable(mutated, stale), distinguishable(mutated, mutated))
        self.assertIn(3, select_inputs(mutated))

    def test_against_every_subset(self):
        rng = random.Random(184)
        for _ in range(100):
            rows = {i: tuple(rng.randrange(3) for _ in range(7)) for i in range(6)}
            def observed(keys):
                return {(i, j) for i, j in itertools.combinations(range(7), 2)
                        if any(rows[k][i] != rows[k][j] for k in keys)}
            goal = observed(rows)
            answer = select_inputs(rows)
            self.assertEqual(observed(answer), goal)
            self.assertEqual(distinguishable(rows, answer), len(goal))
            self.assertFalse(any(observed(s) == goal for s in itertools.combinations(rows, len(answer) - 1)))

    def test_route_screen(self):
        with TemporaryDirectory() as temp:
            p = Path(temp) / "table"
            p.write_text("0 " + "0 " * 514 + "\n1 0")
            with self.assertRaises(ValueError):
                load_counts(p)
            p.write_text("0 1 2 2 | 1:1:0 9:1:1")
            with self.assertRaises(ValueError):
                list(read_routes(p))
            p.write_text("0 1 3 2 | 1:1:0 9:1:0 8:1:2")
            rows = {n: cases(n) for n in range(3)}
            self.assertEqual(screen(rows, [r[2] for r in read_routes(p)])["changed_at_30"], 1)
            with self.assertRaises(ValueError):
                screen(rows, [3])

    def test_degenerate_and_truncated(self):
        self.assertEqual(len(select_inputs({0: (7, 7)})), 0)
        with self.assertRaises(ValueError):
            select_inputs({0: (1, 2), 1: (3,)})

    def test_budget_overflow_triggers_exhaustive_fallback_and_audit_sampling(self):
        from decision_replay import COUNTS_SCHEMA, audit_sample, classify_diff_files, select_with_fallback

        rows = {i: tuple(int(j == i) for j in range(6)) for i in range(6)}
        # Every key is optional only if redundant; construct a 6-row table with 4 optional rows.
        opt_rows = {
            0: (0, 1, 0, 1),
            1: (0, 1, 1, 0),
            2: (0, 1, 0, 0),
            3: (0, 0, 1, 0),
            4: (0, 0, 0, 1),
        }
        fb = select_with_fallback(opt_rows, budget=1)
        self.assertEqual(fb["mode"], "exhaustive_fallback")
        self.assertEqual(fb["selected"], tuple(opt_rows))
        self.assertTrue(fb["reasons"])

        sample = audit_sample(tuple(range(1, 26)), (3, 9), seed="cand-sha-1")
        # 23 remaining -> ceil(2.3) == 3
        self.assertEqual(len(sample), 3)
        self.assertTrue(set(sample).isdisjoint({3, 9}))
        with self.assertRaises(ValueError):
            audit_sample((1, 2, 3), (1,), seed="")

        c_kernel = classify_diff_files(["engine/src/kernels/cuda/vhead_bitplane.cu"])
        self.assertIn("device_kernel", c_kernel["domains"])
        self.assertTrue(c_kernel["unmodeled_paths"])
        self.assertTrue(c_kernel["executable_code_changed"])

        c_plan = classify_diff_files(["engine/include/strata/execution/engine_builder.hpp"])
        self.assertEqual(c_plan["domains"], ["contract_planner"])
        self.assertEqual(c_plan["unmodeled_paths"], [])

        with TemporaryDirectory() as temp:
            p = Path(temp) / "counts"
            p.write_text(f"# schema={COUNTS_SCHEMA}\tgit_tree=abc123\n0 " + "0 " * 514 + "\n", encoding="utf-8")
            self.assertEqual(len(load_counts(p, require_header=True)), 1)
            p.write_text("# schema=bad-v9\tgit_tree=abc123\n0 " + "0 " * 514 + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_counts(p, require_header=True)
            # B6c: CLI fails closed on headerless counts unless --allow-legacy-header is passed
            import subprocess
            p.write_text("0 " + "0 " * 514 + "\n", encoding="utf-8")
            r = Path(temp) / "routes"
            r.write_text("0 1 1 0 | 1:1:1\n", encoding="utf-8")
            script = Path(__file__).resolve().parent / "bench" / "decision_replay.py"
            bad_cli = subprocess.run([sys.executable, str(script), str(p), str(r)], capture_output=True)
            self.assertNotEqual(bad_cli.returncode, 0)
            ok_cli = subprocess.run(
                [sys.executable, str(script), str(p), str(r), "--allow-legacy-header"],
                capture_output=True,
            )
            self.assertEqual(ok_cli.returncode, 0)


if __name__ == "__main__":
    unittest.main()
