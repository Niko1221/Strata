"""Offline regressions for the Q4 Lite attention and residual boundaries."""
import itertools
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]


class Control(unittest.TestCase):
    def test_matrix_and_finite_grid(self):
        # Check coefficients and contractions without rounding the probabilities.
        d = [[1021 if i == j else 1 for j in range(4)] for i in range(4)]
        for row in [*d, *zip(*d)]:
            self.assertEqual(sum(row), 1024)
            self.assertGreaterEqual(min(row), 0)
        for x in itertools.product(range(-3, 4), repeat=4):
            y = [sum(a * b for a, b in zip(row, x)) for row in d]
            self.assertEqual(sum(y), 1024 * sum(x))
            self.assertEqual(max(y) - min(y), 1020 * (max(x) - min(x)))
            for p in (1, 2):
                self.assertLessEqual(sum(abs(t) ** p for t in y),
                                     sum(abs(1024 * t) ** p for t in x))
            self.assertLessEqual(max(map(abs, y)), 1024 * max(map(abs, x)))

    def test_production_helper(self):
        with tempfile.TemporaryDirectory() as directory:
            exe = Path(directory) / "control.exe"
            inc = str(ROOT / "engine/include")
            src = str(Path(__file__).with_name("control.cpp"))
            cmd = (["cl.exe", "/nologo", "/std:c++17", "/EHsc", "/O2", "/I" + inc, src, "/Fe:" + str(exe)]
                   if os.name == "nt" else ["c++", "-std=c++17", "-O2", "-I", inc, src, "-o", str(exe)])
            subprocess.run(cmd, cwd=directory, check=True)
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
