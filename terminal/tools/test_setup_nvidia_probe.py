"""Diagnostics when source setup cannot read the NVIDIA GPU list."""

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup  # noqa: E402


class NvidiaProbe(unittest.TestCase):
    def diagnostic(self, version, amd=False):
        output = io.StringIO()
        with mock.patch.object(setup.engine_component, "nvidia_driver_version", return_value=version), \
             redirect_stdout(output), self.assertRaises(SystemExit) as failure:
            setup.fail_nvidia_gpu_probe(amd)
        self.assertEqual(failure.exception.code, 1)
        return output.getvalue()

    def test_driver_reported_below_cuda_floor(self):
        output = self.diagnostic("470.57.02")
        self.assertIn("NVIDIA driver reported as 470.57.02", output)
        self.assertIn(f"below the CUDA 12 minimum of {setup.CUDA12_COMPAT_DRIVER}", output)
        self.assertIn("guest driver", output)

    def test_a_current_driver_gets_the_query_diagnostic(self):
        output = self.diagnostic("595.71.05")
        self.assertIn("no NVIDIA GPU found by the setup query", output)
        self.assertIn("--query-gpu=compute_cap", output)
        self.assertNotIn("below the CUDA 12 minimum", output)

    def test_unknown_driver_still_gets_help_and_amd_hint(self):
        for version in (None, "[N/A]"):
            with self.subTest(version=version):
                output = self.diagnostic(version, amd=True)
                self.assertIn("check your NVIDIA driver and GPU access", output)
                self.assertIn("--backend hip", output)
                self.assertNotIn("below the CUDA 12 minimum", output)


if __name__ == "__main__":
    unittest.main()
