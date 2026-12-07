"""A pin Strata made itself (the automatic fallback after a failed first start) expires when a newer engine is on the computer; a pin the person made never does."""
from __future__ import annotations

import unittest

from strata_control import engine_component as ec
from strata_control import updater
from tests.terminal.test_updater import UpdaterCase


class FallbackPin(UpdaterCase):

    def pin(self, folder, by=None, failed=None):
        state = updater.State(self.components)
        section = state.section("engine")
        section["pinned"] = folder
        if by:
            section["pin_by"] = by
        if failed:
            section["failed_unproven"] = {failed: "2026-12-04T00:00:00+00:00"}
        state.save()

    def two_engines(self):
        old = self.install_current("0.1.45")
        self.install_current("0.1.46")
        return old.name

    def test_the_fallback_pin_ends_when_a_newer_engine_is_there_and_the_newer_one_is_tried(self):
        old = self.two_engines()
        self.pin(old, by="fallback")
        self.assertEqual(self.resolved(), "0.1.45", "pinned")
        got = updater.expire_fallback_pin(self.components, hardware=self.hardware)
        self.assertEqual(got, {"from": "0.1.45", "to": "0.1.46"})
        self.assertEqual(self.resolved(), "0.1.46")
        section = updater.State(self.components).section("engine")
        self.assertNotIn("pinned", section)
        self.assertNotIn("pin_by", section)
        self.assertEqual((section["unproven"]["version"], section["unproven"]["previous"]), ("0.1.46", old), "its first real start is its test; a failure goes back once more")
        self.assertEqual(updater.State(self.components).data["history"][-1]["action"], "expire-fallback-pin")

    def test_a_pin_the_person_made_never_expires(self):
        old = self.two_engines()
        self.pin(old)                                   # no pin_by: `components rollback` / `components use`
        self.assertIsNone(updater.expire_fallback_pin(self.components, hardware=self.hardware))
        self.assertEqual(self.resolved(), "0.1.45")
        self.assertEqual(ec.pinned_folder(self.components), old)

    def test_a_newer_engine_that_already_failed_does_not_get_another_try(self):
        old = self.two_engines()
        self.pin(old, by="fallback", failed="0.1.46")
        self.assertIsNone(updater.expire_fallback_pin(self.components, hardware=self.hardware))
        self.assertEqual(ec.pinned_folder(self.components), old, "the pin is back as it was")
        self.assertEqual(self.resolved(), "0.1.45")

    def test_looking_is_free_for_a_computer_with_no_pin_of_ours(self):
        """Every start asks: no update folder may be made, no lock taken and no hardware probed unless the file names a pin Strata made itself."""
        from unittest import mock
        fresh = self.components / "never-updated"
        fresh.mkdir(parents=True)
        with mock.patch.object(updater, "detect_hardware", side_effect=AssertionError("probed")), mock.patch.object(updater, "update_lock", side_effect=AssertionError("locked")):
            self.assertIsNone(updater.expire_fallback_pin(fresh))
            self.assertEqual(list(fresh.iterdir()), [], "nothing is created by looking")
            old = self.two_engines()
            self.pin(old)                               # the person's pin: nothing to judge, still no probe
            self.assertIsNone(updater.expire_fallback_pin(self.components))

    def test_without_a_newer_engine_the_pin_stays(self):
        old = self.install_current("0.1.45").name
        self.pin(old, by="fallback")
        self.assertIsNone(updater.expire_fallback_pin(self.components, hardware=self.hardware))
        self.assertEqual(ec.pinned_folder(self.components), old)

    def test_the_automatic_fallback_marks_its_pin_and_a_second_failure_is_not_tried_again(self):
        from unittest import mock
        from strata_control import runtime
        from tests.terminal import update_fixture as fx
        self.install_current()
        self.publish(("0.1.46", fx.GOOD_ENGINE))
        with mock.patch.object(runtime, "start", side_effect=AssertionError("no test load")):
            updater.run_update(self.ctx(memory_check=lambda cfg: (20.0, 58.0)), control=False)
        back = updater.fall_back_from_unproven(self.components, hardware=self.hardware, serving=lambda: [])
        self.assertEqual((back["from"], back["to"]), ("0.1.46", "0.1.45"))
        self.assertEqual(updater.State(self.components).section("engine")["pin_by"], "fallback")
        self.assertIsNone(updater.expire_fallback_pin(self.components, hardware=self.hardware), "0.1.46 failed its first start: not tried again by itself")
        self.assertEqual(self.resolved(), "0.1.45")

    def test_going_back_by_hand_clears_the_fallback_mark(self):
        self.install_current("0.1.45")
        self.publish(("0.1.46", __import__("tests.terminal.update_fixture", fromlist=["GOOD_ENGINE"]).GOOD_ENGINE))
        updater.run_update(self.ctx(), control=False)
        state = updater.State(self.components)
        state.section("engine")["pin_by"] = "fallback"
        state.save()
        updater.rollback_engine(self.ctx())
        self.assertNotIn("pin_by", updater.State(self.components).section("engine"), "a rollback by hand is the person's pin")


if __name__ == "__main__":
    unittest.main()
