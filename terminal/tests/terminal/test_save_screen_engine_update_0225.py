"""0.2.25 (PLAN-0224 item 30, LIVE-TEST-0171): the Save screen listed "the model, 20 GB" and not the 466 MB engine update the launch fetches at its Engine step.

The plan now carries the newer engine of the model's shape that the last check found (a local file), and the Save screen's Download lines show it with its size.
"""
import unittest
from types import SimpleNamespace

from strata_cli.launch import screens


def lines(plan, short=False):
    fake = SimpleNamespace(ctx=SimpleNamespace(download_plan=lambda: plan, offline=False))
    return screens.SaveScreen.download_lines(fake, short)


BASE = {"gb": 20.0, "parts": [{"kind": "weights", "label": "the model", "gb": 20.0}], "engine_usable": True}


class SaveScreenLines(unittest.TestCase):
    def test_the_model_alone_as_before(self):
        self.assertEqual(lines({**BASE, "engine_update": None}), ["the model, 20 GB"])
        self.assertEqual(lines(BASE), ["the model, 20 GB"], "an older plan without the member")

    def test_the_engine_update_is_listed_with_its_size(self):
        plan = {**BASE, "engine_update": {"version": "0.1.71", "gb": 0.47, "installed": "0.1.70"}}
        self.assertEqual(lines(plan), ["the model, 20 GB", "the engine update 0.1.71, 0.47 GB"])
        self.assertEqual(lines(plan, short=True), ["model 20 GB", "engine update 0.1.71 0.47 GB"])

    def test_an_engine_update_alone_is_not_nothing(self):
        plan = {"gb": 0.0, "parts": [], "engine_usable": True, "engine_update": {"version": "0.1.71", "gb": 0.47}}
        self.assertEqual(lines(plan), ["the engine update 0.1.71, 0.47 GB"])

    def test_a_size_that_is_not_known_is_left_out_not_zero(self):
        plan = {**BASE, "engine_update": {"version": "0.1.71", "gb": 0}}
        self.assertEqual(lines(plan), ["the model, 20 GB", "the engine update 0.1.71"])


if __name__ == "__main__":
    unittest.main()
