"""A Qwen4-35B-A3B `.strata` tier (Compact / Balanced / Ultra) with two or more cards selected (#8565).

strata-q4-lite runs on one card (engine/src/q4lite/q4_main.cpp: --gpu / --device is one number), and before this change the second card was
dropped without a word.  Now:
1. `serve/qwen4_kind.two_card_route` says what such a start does: move to the main `strata` engine (a layer split) or stay on one card, and why.
2. A start that stays on one card says so in one line (`strata_engine_args`, announce=True).
3. `strata launch` prepares the tier for the main engine by itself (setup.qwen4_main_prepare_if_needed) and keeps the cards it chose.
4. A config that still names the `.strata` file is a strata-q4-lite start even with STRATA_QWEN4_ON_MAIN=1 in the environment: before, the switch alone
   sent the main engine's flags to strata-q4-lite (exit 2).
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import qwen4_kind as K  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402
from strata_cli.launch import runner as R  # noqa: E402

TIER = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "backend": "cuda", "drafting": "off",
        "args": ["--model", "/m/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "/m/Qwen4-35B-A3B-PLE-Q4.gguf", "--max-ctx", "131072"]}
TWO = {"gpu_roles": {"0": "helper", "1": "main"}, "gpu": [0, 1], "gpu_order": "as_given"}
CONVERTED = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "backend": "cuda",
             "args": ["--pack", "/m/main/compact/pack", "--native", "/m/main/compact/Compact.gguf", "--native-dense-gguf", "/m/main/compact/Compact.gguf", "--kv-grow"]}


class Route(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict(os.environ, {}, clear=False)
        p.start()
        self.addCleanup(p.stop)
        os.environ.pop(F.QWEN4_ON_MAIN_ENV, None)

    def test_one_card_is_left_alone(self):
        self.assertIsNone(K.two_card_route(TIER))
        self.assertIsNone(K.two_card_route({**TIER, "gpu": 1}))
        self.assertIsNone(K.two_card_route({**TIER, "gpu_roles": {"0": "off", "1": "main"}}))

    def test_two_cards_move_to_the_main_engine(self):
        self.assertEqual(K.two_card_route({**TIER, **TWO}), ("convert", ""))
        self.assertEqual(K.two_card_route({**TIER, "gpu": [0, 1]}), ("convert", ""))

    def test_reasons_to_stay_on_one_card(self):
        self.assertEqual(K.two_card_route({**TIER, **TWO}, env={F.QWEN4_ON_MAIN_ENV: "0"}), ("one-card", "off"))
        self.assertEqual(K.two_card_route({**TIER, **TWO, "env": {F.QWEN4_ON_MAIN_ENV: "off"}}), ("one-card", "off"))
        action, why = K.two_card_route({**TIER, **TWO, "parallel": 4})
        self.assertEqual(action, "one-card")
        self.assertIn("4", why)
        self.assertEqual(K.two_card_route({**TIER, **TWO, "backend": "metal"})[0], "one-card")

    def test_converted_and_other_models_are_not_routed(self):
        self.assertIsNone(K.two_card_route({**CONVERTED, **TWO}))
        self.assertIsNone(K.two_card_route({**TWO, "exe": "component:strata-ling32", "arch": "ling32", "model_name": "ling-3.2-air-sq-96",
                                            "args": ["--model", "/m/Ling-3.2-Air-SQ-96.strata"]}))
        self.assertIsNone(K.two_card_route({**TIER, **TWO, "model_name": "my-finetune", "args": ["--model", "/m/my-finetune.strata"]}))     # not one of the three tiers
        self.assertIsNone(K.two_card_route(None))

    def test_the_switch_alone_does_not_send_main_flags_to_strata_q4_lite(self):
        with mock.patch.dict(os.environ, {F.QWEN4_ON_MAIN_ENV: "1"}):
            self.assertTrue(K.is_strata_build(TIER))              # still the .strata file: strata-q4-lite's own flag list
        self.assertFalse(K.is_strata_build(CONVERTED))

    def test_the_note_names_the_cards_and_the_way_out(self):
        text = K.one_card_note({**TIER, **TWO})
        self.assertIn("Compact", text)
        self.assertIn("2 cards", text)
        self.assertIn("strata launch", text)
        self.assertIn("STRATA_QWEN4_ON_MAIN", K.one_card_note({**TIER, **TWO}, "off"))


class StartSaysIt(unittest.TestCase):
    def setUp(self):
        for p in (mock.patch.object(F, "wddm_card", return_value=False), mock.patch.dict(os.environ, {}, clear=False)):
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop(F.QWEN4_ON_MAIN_ENV, None)

    def said(self, cfg):
        with mock.patch("builtins.print") as pr:
            K.strata_engine_args(cfg, None, announce=True)
        return " ".join(str(c) for c in pr.call_args_list)

    def test_two_cards_one_line(self):
        self.assertIn("only one is used", self.said({**TIER, **TWO}))

    def test_one_card_no_line(self):
        self.assertNotIn("only one is used", self.said(TIER))


class Launch(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict(os.environ, {}, clear=False)
        p.start()
        self.addCleanup(p.stop)
        os.environ.pop(F.QWEN4_ON_MAIN_ENV, None)

    def runner(self, prepare):
        events = []
        setup = SimpleNamespace(VEXE="strata-vision", qwen4_main_prepare_if_needed=prepare)
        me = SimpleNamespace(notices=[], emit=lambda stage, text, pct=None, level="info", **_: events.append((level, text)),
                             catalog=SimpleNamespace(strata=SimpleNamespace(setup_module=lambda: setup)))
        return me, events

    def test_prepared_for_the_main_engine_with_the_chosen_cards(self):
        seen = {}

        def prepare(cfg, reader=None, env=None, **_):
            seen["env"] = env
            return {k: v for k, v in CONVERTED.items()}                 # the copy setup returns (its own keys; the launch's cards are put back)
        me, events = self.runner(prepare)
        with mock.patch.object(K, "_resolve_exe_path", return_value=None):
            out = _method()(me, {**TIER, **TWO})
        self.assertTrue(F.is_main_converted_config(out))
        self.assertEqual(out["gpu_roles"], TWO["gpu_roles"])
        self.assertEqual(out["gpu"], [0, 1])
        self.assertEqual(seen["env"], {F.QWEN4_ON_MAIN_ENV: "1"})
        self.assertEqual(me.notices, [])
        self.assertTrue(any("layer split" in t for _, t in events))

    def test_a_refused_prepare_stays_on_one_card_and_says_so(self):
        me, events = self.runner(lambda cfg, **_: cfg)                 # too little disk: setup returns the config as it was
        cfg = {**TIER, **TWO}
        with mock.patch.object(K, "_resolve_exe_path", return_value=None):
            out = _method()(me, cfg)
        self.assertIs(out, cfg)
        self.assertEqual(len(me.notices), 1)
        self.assertIn("only one is used", me.notices[0])
        self.assertEqual(events[-1][0], "warn")

    def test_a_failing_prepare_never_stops_the_launch(self):
        def boom(cfg, **_):
            raise OSError("disk full")
        me, _ = self.runner(boom)
        cfg = {**TIER, **TWO}
        with mock.patch.object(K, "_resolve_exe_path", return_value=None):
            out = _method()(me, cfg)
        self.assertIs(out, cfg)
        self.assertIn("disk full", me.notices[0])

    def test_one_card_launch_is_untouched(self):
        me, events = self.runner(lambda cfg, **_: self.fail("no prepare for one card"))
        self.assertIs(_method()(me, TIER), TIER)
        self.assertEqual(events, [])


def _method():
    """The runner class's apply_qwen4_cards, whatever the class is called."""
    for v in vars(R).values():
        if isinstance(v, type) and "apply_qwen4_cards" in vars(v):
            return vars(v)["apply_qwen4_cards"]
    raise AssertionError("apply_qwen4_cards not found")


if __name__ == "__main__":
    unittest.main()
