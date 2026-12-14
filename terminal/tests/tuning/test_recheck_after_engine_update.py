"""#8162: after an engine update the saved tuning is "tuned on an older engine ... re-check them (about 2 minutes)" (hard: not applied on its own),
and `strata presets recheck` refused it as "this PC changed too much for a re-check". The re-check now runs for that reason alone and a kept
preset applies again; a hard change of the PC itself (graphics card, model file, ...) is still refused. Doubles only."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_cli import tune_commands as TC
from strata_control import autotune, presets, tuning
from tests.tuning.test_autotune import make_ctx
from tests.tuning.test_presets import CFG, RESULT, identity


def newer_engine(**kw) -> dict:
    now = identity(**kw)
    now["engine"].update(version="0.1.74", sha256="e2")           # an update: another version, another binary
    return now


class RecheckAfterEngineUpdate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.dict(os.environ, {"STRATA_PRESET_DIR": str(Path(tmp.name) / "presets")})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.preset = presets.create(RESULT, choices=presets.choices_from_config(CFG), identity=identity(), name="x")
        self.work = tmp.name

    def run_recheck(self, now: dict):
        a = argparse.Namespace(preset=self.preset["id"], target="cfg.json", work_dir=self.work, serve_dir=None, status_file=None,
                               boot_timeout=1.0, gpu_lock=None)
        out = io.StringIO()
        with mock.patch.object(TC, "_load_target", return_value=(Path("cfg.json"), CFG)), \
             mock.patch.object(TC, "_engine_exe", return_value="strata"), \
             mock.patch.object(presets, "current_identity", return_value=now), \
             mock.patch.object(tuning, "engine_flag_inventory", return_value={}), \
             mock.patch.object(autotune, "context_from_config", return_value=make_ctx()), \
             mock.patch("strata_control.tune_session.WorkerSession"), \
             mock.patch.object(autotune, "recheck", return_value={"verdict": "keep", "reason": "", "notes": []}) as rc, \
             contextlib.redirect_stdout(out):
            code = TC._recheck(a, True)
        return code, json.loads(out.getvalue()), rc

    def test_a_tuning_from_an_older_engine_is_rechecked_and_applies_again(self):
        now = newer_engine()
        stale = presets.staleness(self.preset, now)
        self.assertEqual(stale["state"], "hard")
        self.assertFalse(presets.overlay(CFG, now=now)[1]["applied"])
        code, out, rc = self.run_recheck(now)
        self.assertEqual(code, 0, out)
        self.assertEqual(out["verdict"], "keep")
        self.assertTrue(stale["recheck"])
        rc.assert_called_once()
        self.assertTrue(rc.call_args.kwargs["engine_changed"], "the re-check compares with a fresh baseline on the new engine")
        self.assertTrue(presets.overlay(CFG, now=now)[1]["applied"], "kept by the re-check on this engine: applied again")

    def test_a_changed_pc_is_still_refused(self):
        for now in (identity(gpu="RTX 4090"), newer_engine(gpu="RTX 4090"), identity(sha="zzz")):
            self.assertFalse(presets.staleness(self.preset, now).get("recheck"))
            code, out, rc = self.run_recheck(now)
            self.assertEqual(code, 5)
            self.assertFalse(out["ok"])
            self.assertIn("changed too much for a re-check", out["error"]["message"])
            rc.assert_not_called()


if __name__ == "__main__":
    unittest.main()
