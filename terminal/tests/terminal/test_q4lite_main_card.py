"""C1-12 (#8339, #8540): a Qwen4 .strata build on a two-card PC loaded on the Helper card.

Control hands the engine the cards it may use as CUDA_VISIBLE_DEVICES, in the split's staging order - Helper first, Main last
(#1352) - and serve/server.py passes no --gpu.  strata-q4-lite is a one-card engine whose --gpu default is 0, so it started on the
Helper card: the model filled the card the person named Helper and the Main card stayed empty.  The start leaves it the Main card
alone now; a --gpu/--device of the person's own, and "gpu_order": "as_given" (their own layer placement), keep the full list,
because that number counts the cards they see.

    python -m pytest tests/terminal/test_q4lite_main_card.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve import server  # noqa: E402


class MainCardOnly(unittest.TestCase):
    def card(self, cfg, order, *, q4lite=True):
        with mock.patch.object(server.qwen4_kind, "is_strata_build", return_value=q4lite):
            return server.q4lite_main_card_only(cfg, order)

    def test_two_cards_leave_the_main_card(self):
        self.assertEqual(self.card({"args": []}, [0, 1]), 1)
        self.assertEqual(self.card({"args": []}, [2, 0]), 0)

    def test_three_cards_name_the_one_that_runs_the_head(self):
        self.assertEqual(self.card({"args": []}, [0, 1, 2]), 2)

    def test_one_card_is_left_alone(self):
        self.assertIsNone(self.card({"args": []}, [1]))

    def test_another_engine_keeps_the_split_order(self):
        self.assertIsNone(self.card({"args": []}, [0, 1], q4lite=False))

    def test_a_gpu_the_person_set_keeps_the_visible_list(self):
        for args in (["--gpu", "1"], ["--device", "0"], ["--model", "m", "--gpu", "0"]):
            self.assertIsNone(self.card({"args": args}, [0, 1]), args)

    def test_a_gpu_of_the_person_s_own_arguments_keeps_the_list(self):
        with mock.patch.object(server.user_args, "capture", return_value={"args": ["--gpu", "1"]}):
            self.assertIsNone(self.card({"args": ["--model", "m"]}, [0, 1]))

    def test_a_layer_placement_of_the_person_s_keeps_the_list(self):
        self.assertIsNone(self.card({"args": [], "gpu_order": "as_given"}, [0, 1]))
