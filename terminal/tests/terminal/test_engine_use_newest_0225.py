"""0.2.25 (PLAN-0224 item 30, LIVE-TEST-0171): `strata components use newest` after a pin.

The pin of `components rollback` (and of a rolled-forward engine) can sit on the newest engine itself. `use newest` then said "already in use" and kept the pin, so the
engine did not follow updates again, which is what the command is for. It now clears the pin when the engine in use is the newest one.
"""
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from strata_control import engine_component as ec, engine_library as lib, updater
from tests.terminal import update_fixture as fx
from tests.terminal.test_engine_library import folder_of
from tests.terminal.test_updater import UpdaterCase


class UseNewestAfterAPin(UpdaterCase):
    def setUp(self):
        super().setUp()
        self.install_current("0.1.45")
        self.publish(("0.1.46", fx.GOOD_ENGINE))
        updater.run_update(self.ctx(), control=False)           # 0.1.45 stays installed, 0.1.46 is in use
        for target, name, value in ((lib, "_process_uses", False), (updater, "serving_now", [])):
            patch = mock.patch.object(target, name, return_value=value)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(updater, "detect_hardware", return_value=dict(self.hardware))
        patch.start()
        self.addCleanup(patch.stop)

    def cli(self, *args):
        from strata_cli.cli import main
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(args))
        return code, out.getvalue(), err.getvalue()

    def common(self):
        return ["--components-dir", str(self.components)]

    def pin_the_newest_by_going_back_and_forward(self):
        updater.rollback_engine(self.ctx())                      # back to 0.1.45 (pinned)
        self.assertEqual(ec.pinned_folder(self.components), folder_of("0.1.45"))
        out = updater.rollback_engine(self.ctx())                # and forward again: the pin now sits on 0.1.46
        self.assertEqual(out["status"], "rolled-forward")
        self.assertEqual(ec.pinned_folder(self.components), folder_of("0.1.46"), "the rolled-forward engine is pinned: that is how the 0.2.24 client check met it")

    def test_use_newest_clears_a_pin_that_sits_on_the_newest_engine(self):
        self.pin_the_newest_by_going_back_and_forward()
        code, text, err = self.cli("components", "use", "newest", *self.common())
        self.assertEqual(code, 0, text + err)
        self.assertNotIn("already in use", text)
        self.assertIn("follows updates again", text)
        self.assertIsNone(ec.pinned_folder(self.components))
        self.assertEqual(self.resolved(), "0.1.46")

    def test_the_library_answers_unpinned_not_already(self):
        self.pin_the_newest_by_going_back_and_forward()
        out = lib.use_engine(self.ctx(), "qwen", folder_of("0.1.46"))
        self.assertEqual((out["status"], out["changed"], out.get("automatic")), ("switched", True, True))
        self.assertIsNone(ec.pinned_folder(self.components))
        again = lib.use_engine(self.ctx(), "qwen", folder_of("0.1.46"))
        self.assertEqual((again["status"], again["changed"]), ("already", False), "with no pin left it really is already in use")

    def test_an_older_engine_in_use_by_a_pin_still_switches_as_before(self):
        lib.use_engine(self.ctx(), "qwen", folder_of("0.1.45"))
        back = lib.use_engine(self.ctx(), "qwen", folder_of("0.1.46"))
        self.assertEqual((back["status"], back["automatic"]), ("switched", True))
        self.assertIsNone(ec.pinned_folder(self.components))


if __name__ == "__main__":
    unittest.main()
