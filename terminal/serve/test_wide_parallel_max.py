"""Tests for honoring BUILD.json verify_max_t between 8 and 16 in parallel_plan().

    python -m unittest serve.test_wide_parallel_max
"""
from __future__ import annotations

import os
import unittest
from unittest import mock

from serve import kqp_default
from serve.server_parts import engines


def _cfg(**extra) -> dict:
    base = {"args": [], "env": {}, "exe": "/fake/strata"}
    base.update(extra)
    return base


class WideParallelMaxTests(unittest.TestCase):
    def _clean_env(self):
        env = {k: v for k, v in os.environ.items() if k != "STRATA_BATCH_MTP"}
        return mock.patch.dict(os.environ, env, clear=True)

    def test_verify_max_t_8_to_16_widens_parallel_plan(self):
        expected = {
            8: (12, 8, True),
            12: (12, 12, False),
            16: (16, 16, False),
            32: (20, 16, True),
        }
        for vmt, (ask, exp_slots, expects_warn) in expected.items():
            with self._clean_env(), \
                    mock.patch.object(kqp_default, "capped_batch", return_value=(False, 0, "")), \
                    mock.patch.object(kqp_default, "verify_max_t", return_value=vmt):
                batch, slots, line = engines.parallel_plan(_cfg(parallel=ask), [], ask, platform_name="linux")
                self.assertEqual((batch, slots), (ask, exp_slots), f"verify_max_t={vmt}")
                if expects_warn:
                    self.assertIn(f"at most {exp_slots}", line)
                else:
                    self.assertEqual(line, "")

        # Asking above 12 on a verify_max_t=12 build warns at 12.
        with self._clean_env(), \
                mock.patch.object(kqp_default, "capped_batch", return_value=(False, 0, "")), \
                mock.patch.object(kqp_default, "verify_max_t", return_value=12):
            batch, slots, line = engines.parallel_plan(_cfg(parallel=16), [], 16, platform_name="linux")
            self.assertEqual((batch, slots), (16, 12))
            self.assertIn("at most 12", line)

    def test_missing_low_or_invalid_verify_max_t_keeps_parallel_max(self):
        for bad in (None, 4, True, False, "12", 12.5):
            with self._clean_env(), \
                    mock.patch.object(kqp_default, "capped_batch", return_value=(False, 0, "")), \
                    mock.patch.object(kqp_default, "verify_max_t", return_value=bad):
                batch, slots, line = engines.parallel_plan(_cfg(parallel=12), [], 12, platform_name="linux")
                self.assertEqual((batch, slots), (12, engines.PARALLEL_MAX), f"verify_max_t={bad!r}")
                self.assertIn("at most 8", line)

    def test_batch_mtp_and_kqp_parallel_stay_unblocked(self):
        with self._clean_env(), \
                mock.patch.object(kqp_default, "capped_batch", return_value=(False, 0, "")), \
                mock.patch.object(kqp_default, "verify_max_t", return_value=12):
            self.assertEqual(
                engines.parallel_plan(_cfg(parallel=24), ["--batch-mtp"], 24, platform_name="linux"),
                (24, 24, ""),
            )
            self.assertEqual(
                engines.parallel_plan(_cfg(parallel=24, env={"STRATA_KQP_PARALLEL": "1"}), [], 24, platform_name="linux"),
                (24, 24, ""),
            )


if __name__ == "__main__":
    unittest.main()
