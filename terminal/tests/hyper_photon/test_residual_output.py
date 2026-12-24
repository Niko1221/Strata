"""CPU-only regression. On Windows use a VS x64 developer shell."""
from decimal import Decimal as D
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location('recgen', ROOT / 'tools/photon_recgen.py')
if spec is None or spec.loader is None:
    raise ImportError('Missing PHOTON audit module')
recgen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recgen)


class ResidualOutput(unittest.TestCase):
    def test_trace(self):
        # Synthetic bottleneck B(x)=x, reconstructed B(x)=x+b; update x'=x+B(x).
        for bias in (D(0), D('0.001')):
            ref = approx = D(0)
            residuals, errors, outputs = [], [], []
            for _ in range(4):
                reconstruction = approx + bias
                residuals.append(abs(reconstruction - approx))
                ref, approx = ref + ref, approx + reconstruction
                errors.append(abs(approx-ref))
                outputs.append((ref > D('0.01'), approx > D('0.01')))
            report = recgen.audit(residuals, period=4, gain=2, epsilon='0.01')
            self.assertEqual(D(report['trace_peak_bound']), max(errors))
            self.assertEqual(report['period_within_budget'], not bias)
            self.assertEqual(outputs[-1], (False, bool(bias)))
            self.assertEqual(outputs[0], (False, False))


class CpuSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            include = str(ROOT / "engine/include")
            source = str(HERE / "residual_probe.cpp")
            exe = Path(folder) / ("residual_probe.exe" if os.name == "nt" else "residual_probe")
            if os.name == "nt":
                command = ["cl", "/nologo", "/std:c++17", "/EHsc", "/fp:strict", "/utf-8", "/I" + include, source]
            else:
                command = [os.environ.get("CXX", "c++"), "-std=c++17", "-fno-fast-math", "-frounding-math",
                           "-ffp-contract=off", "-I" + include, source, "-o", str(exe)]
            subprocess.run(command, cwd=folder, env=dict(os.environ, TMP=folder, TEMP=folder), check=True)
            cls.rows = subprocess.check_output([str(exe)],
                                                cwd=folder, text=True).splitlines()
            print('CPU probe:', cls.rows)

    def test_fp32_cancellation(self):
        score, bound = map(float, self.rows[4].split())
        self.assertEqual(score, 0)
        self.assertLessEqual(abs(1-score), bound)
        self.assertLess(bound, float('inf'))

    def test_ordered_scores(self):
        for label, row in zip(('cold','warm','mutation','rebuilt'), self.rows[:4], strict=True):
            with self.subTest(label=label):
                keys = [8,8,2,1,-2,-3,-5,16 if label in ('mutation','rebuilt') else -6]
                ids = sorted(range(8), key=lambda i: (-max(keys[i],0),i))[:2]
                self.assertEqual(list(map(int,row.split())), [v for i in ids for v in (i,keys[i])])


if __name__ == '__main__':
    unittest.main(verbosity=2)
