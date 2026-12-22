"""#7918 (owner): starting a model NEVER triggers a draft-layer or drafter download.  The model starts at once; if drafting would help and the file is not on the disk, ONE line offers it with the exact command.
Control's half (strata launch): runner.fetch_missing_drafter (re-ran setup for 5 GB) and runner.ensure_drafter (the DFlash2 drafter) fetch only a drafter the person NAMED in this launch
(--drafting mtp | dflash2, --mtp on: Docker's DRAFTING=mtp); Auto, a saved choice and a plain start only use what is on the disk.  The host's half is app/host/tests/drafter-offer-7918.test.mjs.

    python -m pytest tests/terminal/test_no_drafter_download_at_start_7918.py
"""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from strata_cli.launch import runner
from strata_cli.launch import settings as S
from strata_cli.launch.runner import LaunchError, Runner
from strata_control import drafting, drafting_fetch
from tests.terminal.launch_support import HW_12, Home, catalog

_START = mock.patch.object(Runner, "fresh_install", return_value=False)       # these cases are STARTS of an installed model; the install is tests/terminal/test_fetch_at_install.py (owner 2026-12-17)


def setUpModule():
    _START.start()


def tearDownModule():
    _START.stop()


WANT = {"data_dir": "D", "mode": "auto", "model_name": "m", "backend": "cuda", "archs": [], "family": "qwen", "klass": "other", "mtp_here": True, "args": []}


def make(**settings):
    events: list[str] = []
    r = Runner(S.LaunchSettings(family="qwen", model="Q2_0", **settings), catalog=catalog(HW_12), emit=lambda e: events.append(e.text))
    return r, events


class DrafterIsOnTheDisk(unittest.TestCase):
    """case 1: model and drafter both on the disk: it is used per the Drafting setting, with no prompt and no network"""

    def test_nothing_is_fetched_offered_or_said(self):
        with Home():
            r, events = make()
            want = {**WANT, "mtp_here": True}
            with mock.patch.object(runner, "read_config", return_value={}), mock.patch.object(Runner, "drafting_inputs", return_value=want), \
                    mock.patch.object(Runner, "drafting_signals", return_value={}), mock.patch.object(drafting, "needs_conversion", return_value=False), \
                    mock.patch.object(drafting, "needs_pack", return_value=False), mock.patch.object(drafting, "needs_tuned", return_value=False), \
                    mock.patch.object(drafting_fetch, "ensure_for", side_effect=AssertionError("no network")), \
                    mock.patch.object(Runner, "ensure_model", side_effect=AssertionError("setup must not run")):
                r.ensure_drafter(Path("cfg.json"))
                self.assertEqual(r.fetch_missing_drafter(Path("cfg.json")), Path("cfg.json"))
        self.assertEqual(events, [])
        self.assertEqual(r.notices, [])


class AutoOffersAndNeverFetches(unittest.TestCase):
    """case 2 (and 8, offline: no attempt at all): the model starts without the drafter and one line gives the exact command"""

    def run_both(self, r, *, mtp_missing=True, pack_missing=True, mode="auto"):
        want = {**WANT, "mode": mode, "mtp_here": not mtp_missing}
        decision = mock.Mock(drafter="off")
        with mock.patch.object(runner, "read_config", return_value={"model_name": "m"}), mock.patch.object(Runner, "drafting_inputs", return_value=want), \
                mock.patch.object(Runner, "drafting_signals", return_value={}), mock.patch.object(drafting, "needs_conversion", return_value=False), \
                mock.patch.object(drafting, "needs_pack", return_value=pack_missing), mock.patch.object(drafting, "needs_tuned", return_value=False), \
                mock.patch.object(drafting, "tuned_applies", return_value=False), mock.patch.object(drafting, "decide", return_value=decision), \
                mock.patch.object(drafting, "intel_plain", return_value=False), mock.patch.object(Runner, "feed_without_draft_layer", return_value=False), \
                mock.patch.object(drafting_fetch, "ensure_for", side_effect=AssertionError("a start must not download the drafter")), \
                mock.patch.object(drafting_fetch, "online", side_effect=AssertionError("a start must not even look for a connection")), \
                mock.patch.object(Runner, "ensure_model", side_effect=AssertionError("a start must not run setup to fetch the layer")):
            r.ensure_drafter(Path("cfg.json"))
            return r.fetch_missing_drafter(Path("cfg.json"))

    def test_dflash2_missing_one_line_with_the_command_and_no_download(self):
        with Home():
            r, events = make()
            self.assertEqual(self.run_both(r, mtp_missing=False), Path("cfg.json"))
        self.assertEqual(len(r.notices), 1, r.notices)
        self.assertIn("Faster replies are available: the DFlash2 drafter (about", r.notices[0])
        self.assertIn("strata drafting fetch --family qwen --model Q2_0", r.notices[0])
        self.assertEqual(events, r.notices, "the same line is what the screen shows")

    def test_the_draft_layer_missing_one_line_with_the_setup_command(self):
        with Home():
            r, events = make()
            self.assertEqual(self.run_both(r, pack_missing=False), Path("cfg.json"))
        self.assertEqual(len(r.notices), 1, r.notices)
        self.assertIn("the draft layer (about 5.2 GB) is not downloaded", r.notices[0])
        self.assertIn("strata setup --family qwen --model Q2_0 --mtp on", r.notices[0])

    def test_the_offer_is_said_once_per_launch(self):
        with Home():
            r, _events = make()
            self.run_both(r)                                     # both the DFlash2 drafter and the layer are missing
            self.run_both(r)
        self.assertEqual(len(r.notices), 1, r.notices)

    def test_a_saved_choice_without_a_word_in_this_launch_is_not_a_request(self):
        """the saved Drafting choice (mtp / dflash2 in the model's run config) is read as the launch's mode, but only a word given in THIS launch fetches"""
        with Home():
            r, _events = make()
            self.run_both(r, mode="mtp")
        self.assertEqual(len(r.notices), 1, r.notices)


class DraftingOffIsNeverOffered(unittest.TestCase):
    """case 4"""

    def test_off_chosen_says_nothing(self):
        with Home():
            r, events = make(drafting="off")
            AutoOffersAndNeverFetches().run_both(r, mode="off")
        self.assertEqual(r.notices, [])
        self.assertEqual(events, [])


class ANamedDrafterIsStillFetched(unittest.TestCase):
    """case 3 (a request later works normally) and 9 (Docker DRAFTING=mtp is an explicit fetch; auto is not)"""

    def test_who_may_fetch(self):
        for settings, allowed in (({}, False), ({"drafting": "auto"}, False), ({"drafting": "off"}, False), ({"drafting": "mtp"}, True), ({"drafting": "dflash2"}, True),
                                  ({"mtp": "on"}, True), ({"mtp": "auto"}, False), ({"mtp": "off"}, False)):
            with self.subTest(settings=settings):
                with Home():
                    r, _ = make(**settings)
                self.assertIs(r.drafter_fetch_allowed(), allowed)

    def test_the_named_dflash2_drafter_is_downloaded_and_nothing_is_offered(self):
        with Home():
            r, events = make(drafting="dflash2")
            want = {**WANT}
            with mock.patch.object(runner, "read_config", return_value={}), mock.patch.object(Runner, "drafting_inputs", return_value=want), \
                    mock.patch.object(Runner, "drafting_signals", return_value={}), mock.patch.object(drafting, "needs_conversion", return_value=False), \
                    mock.patch.object(drafting, "needs_pack", return_value=True), mock.patch.object(drafting, "needs_tuned", return_value=False), \
                    mock.patch.object(drafting, "tuned_applies", return_value=False), mock.patch.object(drafting, "drafter_ready", return_value=True), \
                    mock.patch.object(drafting_fetch, "ensure_for", return_value=Path("x")) as fetch:
                r.ensure_drafter(Path("cfg.json"))
        fetch.assert_called_once()
        self.assertTrue(any("Downloading the DFlash2 drafter" in e for e in events), events)
        self.assertEqual(r.notices, [])

    def test_the_named_layer_is_fetched_by_setup_and_a_failed_or_partial_one_never_stops_the_launch(self):
        """case 5: an interrupted / bad download ends in LaunchError; the launch goes on without drafting (setup resumes the partial file next time, tools/mtp_fetch.py checks it)"""
        with Home():
            r, _events = make(drafting="mtp")
            want = {**WANT, "mtp_here": False}
            with mock.patch.object(runner, "read_config", return_value={"model_name": "m"}), mock.patch.object(Runner, "drafting_inputs", return_value=want), \
                    mock.patch.object(Runner, "drafting_signals", return_value={}), mock.patch.object(drafting, "intel_plain", return_value=False), \
                    mock.patch.object(Runner, "feed_without_draft_layer", return_value=False), mock.patch.object(drafting, "decide", return_value=mock.Mock(drafter="off")), \
                    mock.patch.object(Runner, "ensure_model", side_effect=LaunchError("The draft layer's download stopped.", "")) as setup:
                self.assertEqual(r.fetch_missing_drafter(Path("cfg.json")), Path("cfg.json"))
        setup.assert_called_once()
        self.assertFalse(getattr(r, "_layer_fetch", False), "the flag does not stay set")


class TheLayerGoesToStratasFolder(unittest.TestCase):
    """case 7: a model from the person's own folder (gguf_dir): setup puts the layer in Strata's data folder (data/mtp), never beside the person's files"""

    def test_setup_writes_the_layer_under_the_data_folder(self):
        text = (Path(__file__).resolve().parents[2] / "setup.py").read_text(encoding="utf-8")
        self.assertIn('data / "mtp" / "mtp-q2_0.gguf"', text)
        self.assertIn("mtp = (find_in(roots, \"mtp/mtp-q2_0.gguf\") or data / \"mtp\" / \"mtp-q2_0.gguf\").parent", text)


if __name__ == "__main__":
    unittest.main()
