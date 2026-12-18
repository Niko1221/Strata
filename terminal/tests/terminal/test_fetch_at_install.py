"""Owner decision 2026-12-17, "fetch at install": INSTALLING (downloading) a model also downloads its drafter as part of the same download; a START of an installed model never downloads anything
(#7918 stays, tests/terminal/test_no_drafter_download_at_start_7918.py). The plan says what will happen in both cases.

    python -m pytest tests/terminal/test_fetch_at_install.py
"""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from strata_cli.launch import runner
from strata_cli.launch import settings as S
from strata_cli.launch.runner import Runner
from strata_control import drafting, drafting_fetch
from tests.terminal.launch_support import HW_12, Home, catalog

WANT = {"data_dir": "D", "mode": "auto", "model_name": "m", "backend": "cuda", "archs": [], "family": "qwen", "klass": "other", "mtp_here": False, "args": []}


def make(**settings):
    events: list[str] = []
    return Runner(S.LaunchSettings(family="qwen", model="Q2_0", **settings), catalog=catalog(HW_12), emit=lambda e: events.append(e.text)), events


def patched(pack_missing=True):
    return [mock.patch.object(runner, "read_config", return_value={"model_name": "m"}), mock.patch.object(Runner, "drafting_inputs", return_value=WANT),
            mock.patch.object(Runner, "drafting_signals", return_value={}), mock.patch.object(drafting, "needs_conversion", return_value=False),
            mock.patch.object(drafting, "needs_pack", return_value=pack_missing), mock.patch.object(drafting, "needs_tuned", return_value=False),
            mock.patch.object(drafting, "tuned_applies", return_value=False), mock.patch.object(drafting, "drafter_ready", return_value=True),
            mock.patch.object(Runner, "feed_without_draft_layer", return_value=False), mock.patch.object(drafting, "intel_plain", return_value=False)]


class Enter:
    def __init__(self, items):
        self.items = items

    def __enter__(self):
        return [m.start() for m in self.items]

    def __exit__(self, *exc):
        for m in reversed(self.items):
            m.stop()


class WhoMayFetch(unittest.TestCase):
    def test_a_model_not_installed_yet_fetches_its_drafter_with_the_download(self):
        with Home():
            r, _ = make()
            self.assertTrue(r.fresh_install(), "nothing is installed in this Home")
            self.assertTrue(r.drafter_fetch_allowed(), "Auto, nobody named a drafter: the install brings it")

    def test_a_start_of_an_installed_model_fetches_nothing_unless_named(self):
        with Home(), mock.patch.object(Runner, "installed_state", return_value=(Path("cfg.json"), {"x": 1})):
            r, _ = make()
            self.assertFalse(r.fresh_install())
            self.assertFalse(r.drafter_fetch_allowed())
            named, _ = make(drafting="dflash2")
            self.assertTrue(named.drafter_fetch_allowed())

    def test_the_install_decision_is_kept_for_the_rest_of_the_launch(self):
        with Home():
            r, _ = make()
            r._installing = True                               # ensure_model saw no installed model
            with mock.patch.object(Runner, "installed_state", return_value=(Path("cfg.json"), {"x": 1})):       # ... and setup then installed it
                self.assertTrue(r.fresh_install())
                self.assertTrue(r.drafter_fetch_allowed())


class FreshInstallFetches(unittest.TestCase):
    def test_a_fresh_install_downloads_the_drafter_and_offers_nothing(self):
        with Home():
            r, events = make()
            with Enter(patched()), mock.patch.object(drafting_fetch, "ensure_for", return_value=Path("x")) as fetch:
                r.ensure_drafter(Path("cfg.json"))
        fetch.assert_called_once()
        self.assertTrue(any("Downloading the DFlash2 drafter" in e for e in events), events)
        self.assertEqual(r.notices, [])


class StartDoesNotFetchAndOffers(unittest.TestCase):
    def test_a_start_with_a_missing_drafter_does_not_fetch_and_prints_the_offer_line(self):
        with Home(), mock.patch.object(Runner, "installed_state", return_value=(Path("cfg.json"), {"x": 1})):
            r, events = make()
            with Enter(patched()), mock.patch.object(drafting_fetch, "ensure_for", side_effect=AssertionError("a start must not download")), \
                    mock.patch.object(drafting_fetch, "online", side_effect=AssertionError("a start must not look for a connection")):
                r.ensure_drafter(Path("cfg.json"))
        self.assertEqual(len(r.notices), 1, r.notices)
        self.assertIn("Faster replies are available: the DFlash2 drafter (about", r.notices[0])
        self.assertIn("strata drafting fetch --family qwen --model Q2_0", r.notices[0])


class PlanIsTruthful(unittest.TestCase):
    def line(self, r):
        with Enter(patched()):
            return r.drafting_plan_line()

    def test_plan_of_a_fresh_install_says_the_drafter_comes_with_the_model(self):
        with Home():
            r, _ = make()
            self.assertEqual(self.line(r), "Drafting: DFlash2 (its drafter is downloaded with the model)")

    def test_plan_of_a_start_does_not_promise_a_download(self):
        with Home(), mock.patch.object(Runner, "installed_state", return_value=(Path("cfg.json"), {"x": 1})):
            r, _ = make()
            with mock.patch.object(drafting, "decide", return_value=drafting.Decision("off", "off")):
                text = self.line(r)
        self.assertNotIn("downloaded first", text)
        self.assertNotIn("downloaded with the model", text)
        self.assertIn("strata drafting fetch --family qwen --model Q2_0", text)

    def test_the_download_list_counts_the_drafter_for_an_install_and_not_for_a_start(self):
        with Home():
            r, _ = make()
            with Enter(patched()), mock.patch.object(drafting, "tuned_applies", return_value=False):
                part = r.drafter_part()
            self.assertIsNotNone(part)
            self.assertEqual(part["kind"], "dflash2")
        with Home(), mock.patch.object(Runner, "installed_state", return_value=(Path("cfg.json"), {"x": 1})):
            r, _ = make()
            with Enter(patched()):
                self.assertIsNone(r.drafter_part())
            named, _ = make(drafting="dflash2")
            with Enter(patched()), mock.patch.object(drafting, "tuned_applies", return_value=False):
                self.assertIsNotNone(named.drafter_part())


if __name__ == "__main__":
    unittest.main()
