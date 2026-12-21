"""EXACT by default on the RTX 30 cards that hold the model (owner, 2026-12-16: "on for RTX 30 cards with 20 GB+"): the Control sets STRATA_RTX30_Q4_EXACT=1 in the engine's environment for a Qwen4 start on ONE
discrete sm_86 card of 20 GiB or more, never the fast switch, never for another card; a name of the person's wins (=0 too).

    python -m pytest tests/terminal/test_rtx30_exact_default.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import qwen4_kind as K  # noqa: E402
from strata_control import engine_component as EC  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402

RTX3090 = {"arch": "sm_86", "mib": 24576, "name": "NVIDIA GeForce RTX 3090"}
RTX3090TI = {"arch": "sm_86", "mib": 24564, "name": "NVIDIA GeForce RTX 3090 Ti"}
A6000 = {"arch": "sm_86", "mib": 49140, "name": "NVIDIA RTX A6000"}
A5000 = {"arch": "sm_86", "mib": 24564, "name": "NVIDIA RTX A5000"}
RTX3060 = {"arch": "sm_86", "mib": 12288, "name": "NVIDIA GeForce RTX 3060"}
RTX3080 = {"arch": "sm_86", "mib": 10240, "name": "NVIDIA GeForce RTX 3080"}
RTX3080TI = {"arch": "sm_86", "mib": 12288, "name": "NVIDIA GeForce RTX 3080 Ti"}
A4000 = {"arch": "sm_86", "mib": 16376, "name": "NVIDIA RTX A4000"}
RTX4090 = {"arch": "sm_89", "mib": 24564, "name": "NVIDIA GeForce RTX 4090"}
A100 = {"arch": "sm_80", "mib": 81920, "name": "NVIDIA A100"}
RTX5090 = {"arch": "sm_120", "mib": 32607, "name": "NVIDIA GeForce RTX 5090"}
ORIN = {"arch": "sm_87", "mib": 0, "name": "Orin"}

GGUF = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "backend": "cuda",
        "args": ["--pack", "/d/packs/qwen4-35b-a3b-ud-q4_k_xl", "--native", "/d/models/trunk40.gguf", "--spec", "2"]}


def run(cfg, cards, env=None, *, version="0.1.83", args=None):
    env = {} if env is None else env
    with mock.patch.object(F, "installed_engine_version", lambda components=None: version):
        return K.with_rtx30_exact_env(cfg, list(args if args is not None else cfg.get("args") or []), env, cards=cards, announce=False)


class WhichCards(unittest.TestCase):
    def test_a_big_discrete_rtx_30_gets_exact_only(self):
        for card in (RTX3090, RTX3090TI, A6000, A5000):
            env = run(GGUF, [card])
            self.assertEqual(env, {"STRATA_RTX30_Q4_EXACT": "1"}, card["name"])        # EXACT alone: never STRATA_RTX30_Q4 (fast), never PF_EXP
            self.assertNotIn("STRATA_RTX30_Q4", env)
            self.assertNotIn("STRATA_RTX30_Q4_PF_EXP", env)

    def test_smaller_rtx_30_and_other_architectures_get_nothing(self):
        for card in (RTX3060, RTX3080, RTX3080TI, A4000, RTX4090, A100, RTX5090, ORIN):
            self.assertEqual(run(GGUF, [card]), {}, card["name"])

    def test_the_threshold_is_20_gib(self):
        self.assertEqual(run(GGUF, [dict(RTX3090, mib=20480)]), {"STRATA_RTX30_Q4_EXACT": "1"})
        self.assertEqual(run(GGUF, [dict(RTX3090, mib=20479)]), {})
        self.assertEqual(run(GGUF, [dict(RTX3090, mib=0)]), {})

    def test_no_card_read_means_nothing(self):
        self.assertEqual(run(GGUF, []), {})
        self.assertEqual(run(GGUF, [{"arch": "", "mib": 24576, "name": "x"}]), {})


class SeveralCards(unittest.TestCase):
    def test_one_named_card_decides(self):
        cfg = dict(GGUF, gpu=1)
        self.assertEqual(run(cfg, [RTX4090, RTX3090]), {"STRATA_RTX30_Q4_EXACT": "1"})      # card 1 is the 3090
        self.assertEqual(run(dict(GGUF, gpu=0), [RTX4090, RTX3090]), {})                      # card 0 is a 4090
        self.assertEqual(run(dict(GGUF, gpu=0), [RTX3090, RTX4090]), {"STRATA_RTX30_Q4_EXACT": "1"})

    def test_a_split_or_an_unnamed_card_among_several_gets_nothing(self):
        self.assertEqual(run(dict(GGUF, gpu="0,1"), [RTX3090, RTX3090]), {})                  # a layer split is not measured
        self.assertEqual(run(dict(GGUF, gpu="0,1"), [RTX3090, RTX4090]), {})                  # mixed architectures: never
        self.assertEqual(run(GGUF, [RTX3090, RTX3090]), {})                                    # no card named, two cards: the engine's default card is not known here
        self.assertEqual(run(GGUF, [RTX3090, RTX4090]), {})
        self.assertEqual(run(dict(GGUF, gpu=5), [RTX3090]), {})                                # a card number that is not there

    def test_one_card_unnamed_is_that_card(self):
        self.assertEqual(run(GGUF, [A6000]), {"STRATA_RTX30_Q4_EXACT": "1"})


class PersonsChoiceWins(unittest.TestCase):
    def test_either_name_in_the_environment_leaves_it_alone(self):
        for have in ({"STRATA_RTX30_Q4_EXACT": "0"}, {"STRATA_RTX30_Q4_EXACT": "1"}, {"STRATA_RTX30_Q4": "1"}, {"STRATA_RTX30_Q4": "0"}):
            env = run(GGUF, [RTX3090], dict(have))
            self.assertEqual(env, have, have)                                                  # unchanged: =0 stays 0, a fast request stays fast

    def test_the_config_env_counts_the_same(self):
        # serve puts the config's own env entries into env before this runs (serve/server.py): the same dict
        cfg = dict(GGUF, env={"STRATA_RTX30_Q4_EXACT": "0"})
        env = dict(cfg["env"])
        self.assertEqual(run(cfg, [RTX3090], env), {"STRATA_RTX30_Q4_EXACT": "0"})


class WhereItApplies(unittest.TestCase):
    def test_needs_an_engine_with_it(self):
        self.assertEqual(run(GGUF, [RTX3090], version="0.1.82"), {})
        self.assertEqual(run(GGUF, [RTX3090], version="0.1.81"), {})
        self.assertEqual(run(GGUF, [RTX3090], version=None), {})
        self.assertEqual(run(GGUF, [RTX3090], version="0.1.83"), {"STRATA_RTX30_Q4_EXACT": "1"})
        self.assertEqual(run(GGUF, [RTX3090], version="0.1.84"), {"STRATA_RTX30_Q4_EXACT": "1"})

    def test_other_backends_and_other_models(self):
        self.assertEqual(run(dict(GGUF, backend="hip"), [RTX3090]), {})
        self.assertEqual(run(dict(GGUF, backend="sycl"), [RTX3090]), {})
        self.assertEqual(run(dict(GGUF, backend="metal"), [RTX3090]), {})
        self.assertEqual(run({"exe": "C:/engine/strata.exe", "arch": "qwen3.8-flash-next", "backend": "cuda", "args": []}, [RTX3090]), {})   # another family

    def test_a_tier_still_on_strata_q4_lite_gets_nothing(self):
        cfg = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "backend": "cuda",
               "args": ["--model", "/d/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "/d/PLE.gguf", "--max-ctx", "32768"]}
        with mock.patch.object(F, "uses_standalone_host", lambda *a, **k: True):
            self.assertEqual(run(cfg, [RTX3090]), {})                                          # the q4-lite program reads STRATA_RTX30_Q4* differently: not touched

    def test_the_note_names_the_card_and_the_off_switch(self):
        env = {}
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.83"), mock.patch("builtins.print") as shown:
            K.with_rtx30_exact_env(GGUF, list(GGUF["args"]), env, cards=[RTX3090])
        text = " ".join(str(c.args[0]) for c in shown.call_args_list)
        self.assertIn("RTX 3090", text)
        self.assertIn("24 GB", text)
        self.assertIn("STRATA_RTX30_Q4_EXACT=0", text)


class CardsFromNvidiaSmi(unittest.TestCase):
    def test_parses_the_three_fields_in_card_order(self):
        answers = {"compute_cap": ["8.6", "8.9"], "memory.total": ["24576 MiB", "24564 MiB"], "name": ["NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 4090"]}
        with mock.patch.object(EC, "_smi_query", lambda field: list(answers[field])):
            cards = EC.cuda_cards_present()
        self.assertEqual(cards, [{"arch": "sm_86", "mib": 24576, "name": "NVIDIA GeForce RTX 3090"}, {"arch": "sm_89", "mib": 24564, "name": "NVIDIA GeForce RTX 4090"}])

    def test_unreadable_or_misaligned_answers_give_no_card(self):
        with mock.patch.object(EC, "_smi_query", lambda field: []):
            self.assertEqual(EC.cuda_cards_present(), [])
        answers = {"compute_cap": ["8.6"], "memory.total": ["24576 MiB", "1 MiB"], "name": ["x"]}
        with mock.patch.object(EC, "_smi_query", lambda field: list(answers[field])):
            self.assertEqual(EC.cuda_cards_present(), [])

    def test_a_chip_without_card_memory_is_not_big_enough(self):
        answers = {"compute_cap": ["8.6"], "memory.total": ["[N/A]"], "name": ["x"]}
        with mock.patch.object(EC, "_smi_query", lambda field: list(answers[field])):
            cards = EC.cuda_cards_present()
        self.assertEqual(cards[0]["mib"], 0)
        self.assertEqual(run(GGUF, cards), {})

    def test_the_default_reads_nvidia_smi(self):
        answers = {"compute_cap": ["8.6"], "memory.total": ["24576 MiB"], "name": ["NVIDIA GeForce RTX 3090"]}
        with mock.patch.object(EC, "_smi_query", lambda field: list(answers[field])), mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.83"):
            env = K.with_rtx30_exact_env(GGUF, list(GGUF["args"]), {}, announce=False)
        self.assertEqual(env, {"STRATA_RTX30_Q4_EXACT": "1"})


class ServeCallsIt(unittest.TestCase):
    def test_the_engine_environment_builder_calls_it_for_qwen4_only(self):
        text = (TERMINAL / "serve" / "server.py").read_text(encoding="utf-8")
        self.assertIn("qwen4_kind.with_rtx30_exact_env(cfg,", text)
        before, after = text.split("if qwen4_kind.is_qwen4(cfg):", 1)
        self.assertIn("with_rtx30_exact_env", after.split("# #6497", 1)[0])


if __name__ == "__main__":
    unittest.main()
