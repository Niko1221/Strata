"""One `strata update` keeps the engine of every card make this PC holds current (#8194).

The update installs the engine of ONE make: the one this PC resolves to (a saved choice, `--backend`, else detection), and
`make_guard` (#3688) keeps it there. On a PC with an AMD card beside an NVIDIA one that left the second card's engine at the
version it was installed with, for good - `strata update` said "up to date" and downloaded nothing for it. These are the three
places the decision is made: which makes are refreshed, that a secondary make writes its own state, and that a secondary step
never switches the engine in use.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import updater

LINUX = "linux-x86_64"

CUDA_HERE = {"platform": LINUX, "backend": "cuda", "backend_source": "saved choice", "runtime": "0.1.75.0",
             "makes": ["cuda", "hip"], "cuda_archs": ["sm_89"], "gfx": [], "gpu_names": [], "nvidia_driver": "580.65",
             "variant_wanted": ""}
HIP_HERE = {**CUDA_HERE, "backend": "hip", "backend_source": "installed engine", "cuda_archs": [],
            "gfx": ["gfx1201"], "gpu_names": ["AMD Radeon AI PRO R9700"]}


class Store(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def ctx(self, **hardware):
        return updater.Context(components=self.root, source="", trusted={}, hardware={**CUDA_HERE, **hardware})


class WhichMakes(Store):
    def other(self, installed=("cuda", "hip"), cards=("cuda", "hip"), **hardware):
        with mock.patch.object(updater, "installed_gpu_makes", return_value=set(installed)), \
                mock.patch.object(updater, "detect_hardware", side_effect=lambda environ=None: {**HIP_HERE,
                                                                                                "backend": "hip"}):
            return updater.other_makes(self.ctx(makes=list(cards), **hardware))

    def test_the_other_card_gets_an_entry_and_the_make_this_pc_runs_does_not(self):
        rows = self.other()
        self.assertEqual([make for make, _ in rows], ["hip"])
        self.assertEqual(rows[0][1]["backend"], "hip")
        # "installed engine" and not "requested": `make_guard` reads it as the make that already has an engine here, not a card change
        self.assertEqual(rows[0][1]["backend_source"], "installed engine")

    def test_one_card_means_nothing_to_refresh(self):
        self.assertEqual(self.other(cards=("cuda",)), [])

    def test_a_card_with_no_engine_installed_is_not_given_one(self):
        # keeping what is here current, never adding a second make on its own (that is a card change: make_guard)
        self.assertEqual(self.other(installed=("cuda",)), [])

    def test_an_asked_for_make_stays_the_only_one_updated(self):
        self.assertEqual(self.other(backend_source="requested"), [])
        self.assertEqual(self.other(backend_source="environment"), [])

    def test_detection_for_the_other_make_that_cannot_name_it_is_skipped(self):
        with mock.patch.object(updater, "installed_gpu_makes", return_value={"cuda", "hip"}), \
                mock.patch.object(updater, "detect_hardware", return_value={**HIP_HERE, "backend": "sycl"}):
            self.assertEqual(updater.other_makes(self.ctx()), [])

    def test_a_sycl_card_beside_the_one_in_use_is_covered_too(self):
        with mock.patch.object(updater, "installed_gpu_makes", return_value={"cuda", "sycl"}), \
                mock.patch.object(updater, "detect_hardware", return_value={**HIP_HERE, "backend": "sycl"}):
            rows = updater.other_makes(self.ctx(makes=["cuda", "sycl"]))
        self.assertEqual([make for make, _ in rows], ["sycl"])


class OwnState(Store):
    def state(self):
        return updater.State(self.root)

    def test_a_secondary_make_writes_under_its_own_key_and_leaves_the_engine_in_use_alone(self):
        state = self.state()
        state.section("engine").update({"active": "0.1.73-linux-x86_64-cuda-cuda13", "previous": "0.1.72-linux-x86_64-cuda-cuda13"})
        mine = updater.MakeState(state, "hip")
        mine.section("engine").update({"active": "0.1.73-linux-x86_64-hip-rx9070", "failed": {"0.1.74": {"reason": "x"}}})
        mine.save()

        again = self.state()
        engine = again.section("engine")
        self.assertEqual(engine["active"], "0.1.73-linux-x86_64-cuda-cuda13")
        self.assertEqual(engine["previous"], "0.1.72-linux-x86_64-cuda-cuda13")
        self.assertNotIn("failed", engine)
        self.assertEqual(engine["makes"]["hip"]["active"], "0.1.73-linux-x86_64-hip-rx9070")
        self.assertIn("0.1.74", engine["makes"]["hip"]["failed"])

    def test_a_failure_mark_of_one_make_does_not_hold_the_other_make_back(self):
        # the same version string exists for every make: a 0.1.74 that failed on the NVIDIA card must not mark the AMD 0.1.74 as failed
        state = self.state()
        state.section("engine")["failed"] = {"0.1.74": {"reason": "attn_run: unspecified launch failure"}}
        self.assertNotIn("0.1.74", updater.MakeState(state, "hip").section("engine").get("failed", {}))

    def test_history_entries_say_which_card_they_were_for(self):
        state = self.state()
        updater.MakeState(state, "hip").history({"action": "update-engine-other-make", "to": "0.1.74"})
        state.save()
        entry = self.state().data["history"][-1]
        self.assertEqual((entry["action"], entry["make"], entry["to"]), ("update-engine-other-make", "hip", "0.1.74"))


class Steps(Store):
    def test_one_step_per_other_make_and_it_installs_without_switching(self):
        seen = {}

        def fake_update_engine(ctx, feed, state, *, switch=True):
            seen["hardware"] = ctx.hardware
            seen["state"] = state
            seen["switch"] = switch
            return {"component": "engine", "status": "updated", "make": ctx.hardware.get("backend"), "changed": True}

        with mock.patch.object(updater, "installed_gpu_makes", return_value={"cuda", "hip"}), \
                mock.patch.object(updater, "detect_hardware", return_value=dict(HIP_HERE)), \
                mock.patch.object(updater, "update_engine", fake_update_engine):
            steps = updater._other_make_steps(self.ctx(), feed=mock.sentinel.feed, state=updater.State(self.root), engine=True)
            self.assertEqual(len(steps), 1)
            name, step = steps[0]
            out = step()

        self.assertEqual(name, "engine")
        self.assertFalse(seen["switch"])                      # another card's engine is kept current, never made the one in use
        self.assertEqual(seen["hardware"]["backend"], "hip")
        self.assertIsInstance(seen["state"], updater.MakeState)
        self.assertEqual(out["status"], "updated")

    def test_no_steps_when_the_engine_step_is_off(self):
        self.assertEqual(updater._other_make_steps(self.ctx(), feed=mock.sentinel.feed, state=updater.State(self.root), engine=False), [])

    def test_a_failure_names_the_card_it_was_for(self):
        with mock.patch.object(updater, "installed_gpu_makes", return_value={"cuda", "hip"}), \
                mock.patch.object(updater, "detect_hardware", return_value=dict(HIP_HERE)), \
                mock.patch.object(updater, "update_engine", side_effect=updater.UpdateError("no disk space", 6)):
            (_, step), = updater._other_make_steps(self.ctx(), feed=mock.sentinel.feed, state=updater.State(self.root), engine=True)
            with self.assertRaises(updater.UpdateError) as caught:
                step()
        self.assertEqual(caught.exception.exit_code, 6)
        self.assertIn("AMD", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
