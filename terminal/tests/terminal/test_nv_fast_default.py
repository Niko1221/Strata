"""Faster by default where measured (owner, 2026-12-17: "an optimization that is faster with quality within noise and stable goes ON by default", and only where it helps: per tier, not per card).
The Control sets a row of qwen4_family.NV_FAST_DEFAULTS in the engine's environment for a Qwen4 start of that build on ONE NVIDIA card of that architecture: STRATA_SM120_PERF=1 for the Compact tier on
sm_120 (lane FASTSET, RTX 5080).  Nothing for another build, card, split, backend or an older engine; any #8211 name of the person's wins (=0 too).

    python -m pytest tests/terminal/test_nv_fast_default.py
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
from strata_control import qwen4_family as F  # noqa: E402

RTX5080 = {"arch": "sm_120", "mib": 16303, "name": "NVIDIA GeForce RTX 5080"}
RTX5090 = {"arch": "sm_120", "mib": 32607, "name": "NVIDIA GeForce RTX 5090"}
RTX5070 = {"arch": "sm_120", "mib": 12227, "name": "NVIDIA GeForce RTX 5070"}
RTX5070TI = {"arch": "sm_120", "mib": 16303, "name": "NVIDIA GeForce RTX 5070 Ti"}
RTX5060TI = {"arch": "sm_120", "mib": 16311, "name": "NVIDIA GeForce RTX 5060 Ti"}
RTX5090_LAPTOP = {"arch": "sm_120", "mib": 24463, "name": "NVIDIA GeForce RTX 5090 Laptop GPU"}
PRO6000 = {"arch": "sm_120", "mib": 97887, "name": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"}
RTX4090 = {"arch": "sm_89", "mib": 24564, "name": "NVIDIA GeForce RTX 4090"}
RTX3090 = {"arch": "sm_86", "mib": 24576, "name": "NVIDIA GeForce RTX 3090"}
GB10 = {"arch": "sm_121", "mib": 0, "name": "NVIDIA GB10"}

# the main-route Compact config the rc-0234 Control writes (setup.qwen4_main_prepare_if_needed on a CUDA box; paths shortened)
COMPACT = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "backend": "cuda",
           "qwen4_mtp": "/d/main/compact/mtp/rt", "qwen4_mtp_mode": "auto", "env": {"STRATA_PREFILL_CPU_SHARE": "auto"},
           "args": ["--pack", "/d/main/compact/pack", "--native", "/d/main/compact/Compact.gguf", "--native-dense-gguf", "/d/main/compact/Compact.gguf",
                    "--ple-gguf", "/d/Qwen4-35B-A3B-PLE-Q4.gguf", "--expert-profile", "/d/main/compact/profile.bin", "--kv", "int8", "--spec", "2", "--max-context", "131072"]}
BALANCED = dict(COMPACT, model_name="qwen4-35b-a3b-balanced",
                args=[a.replace("compact", "balanced").replace("Compact", "Balanced") for a in COMPACT["args"]])
ULTRA = dict(COMPACT, model_name="qwen4-35b-a3b-ultra", args=[a.replace("compact", "ultra").replace("Compact", "Ultra") for a in COMPACT["args"]])
GGUF = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "backend": "cuda",
        "args": ["--pack", "/d/packs/qwen4-35b-a3b-ud-q4_k_xl", "--native", "/d/models/trunk40.gguf", "--spec", "2"]}


def run(cfg, cards, env=None, *, version="0.1.84", args=None):
    env = {} if env is None else env
    with mock.patch.object(F, "installed_engine_version", lambda components=None: version), \
            mock.patch.object(F, "is_main_converted_config", lambda c, a=None: True):
        return K.with_nv_fast_env(cfg, list(args if args is not None else cfg.get("args") or []), env, cards=cards, announce=False)


class TheTable(unittest.TestCase):
    def test_rows_are_switch_arch_builds_cards(self):
        for name, arch, builds, words in F.NV_FAST_DEFAULTS:
            self.assertIn(name, F.NV_FAST_NAMES)
            self.assertTrue(arch.startswith("sm_"))
            self.assertTrue(builds and all(b in F.BUILDS or b in F.GGUF_BUILDS for b in builds), builds)
            self.assertIsInstance(words, tuple)
        self.assertIn(("STRATA_SM120_PERF", "sm_120", ("Compact",), ("RTX 5080", "RTX 5090", "RTX PRO 6000")), F.NV_FAST_DEFAULTS)

    def test_only_measured_rows(self):
        # the measured rows only: sm_89 / sm_86 Compact were slower in prompt (-30 % / -12 %), so no Compact row on those architectures
        for name, arch, builds, words in F.NV_FAST_DEFAULTS:
            if arch in ("sm_89", "sm_86"):
                self.assertNotIn("Compact", builds)


class WhereItApplies(unittest.TestCase):
    def test_compact_on_the_measured_sm_120_skus_gets_sm120_perf(self):
        for card in (RTX5080, RTX5090, PRO6000):
            self.assertEqual(run(COMPACT, [card]), {"STRATA_SM120_PERF": "1"}, card["name"])

    def test_other_sm_120_cards_keep_their_environment(self):
        # the engine ignores STRATA_SM120_PERF=1 on them (nv8211.hpp: a 5070 needs STRATA_SM120_5070, other 12.0 cards STRATA_SM120_UNMEASURED); the Control adds nothing,
        # so a 5070's start environment is exactly the one of the release before
        for card in (RTX5070, RTX5070TI, RTX5060TI, RTX5090_LAPTOP):
            self.assertEqual(run(COMPACT, [card]), {}, card["name"])

    def test_other_tiers_on_sm_120_get_nothing(self):
        for cfg in (BALANCED, ULTRA, GGUF):
            self.assertEqual(run(cfg, [RTX5080]), {}, cfg["model_name"])

    def test_compact_on_other_architectures_gets_nothing(self):
        for card in (RTX4090, RTX3090, GB10):
            self.assertEqual(run(COMPACT, [card]), {}, card["name"])

    def test_needs_the_measured_engine(self):
        self.assertEqual(run(COMPACT, [RTX5080], version="0.1.83"), {})
        self.assertEqual(run(COMPACT, [RTX5080], version=None), {})
        self.assertEqual(run(COMPACT, [RTX5080], version="0.1.84"), {"STRATA_SM120_PERF": "1"})

    def test_other_backends_and_families(self):
        for be in ("hip", "sycl", "metal"):
            self.assertEqual(run(dict(COMPACT, backend=be), [RTX5080]), {}, be)
        self.assertEqual(run({"exe": "C:/engine/strata.exe", "arch": "qwen3.8-flash-next", "backend": "cuda", "args": []}, [RTX5080]), {})

    def test_a_tier_still_on_strata_q4_lite_gets_nothing(self):
        cfg = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "backend": "cuda",
               "args": ["--model", "/d/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", "/d/PLE.gguf", "--max-ctx", "32768"]}
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.84"):
            self.assertEqual(K.with_nv_fast_env(cfg, list(cfg["args"]), {}, cards=[RTX5080], announce=False), {})   # not main-converted: untouched


class SeveralCards(unittest.TestCase):
    def test_one_named_card_decides(self):
        self.assertEqual(run(dict(COMPACT, gpu=1), [RTX4090, RTX5080]), {"STRATA_SM120_PERF": "1"})
        self.assertEqual(run(dict(COMPACT, gpu=0), [RTX4090, RTX5080]), {})

    def test_a_split_or_an_unnamed_card_among_several_gets_nothing(self):
        self.assertEqual(run(dict(COMPACT, gpu="0,1"), [RTX5080, RTX5080]), {})
        self.assertEqual(run(COMPACT, [RTX5080, RTX5090]), {})
        self.assertEqual(run(dict(COMPACT, gpu=4), [RTX5080]), {})
        self.assertEqual(run(COMPACT, []), {})


class PersonsChoiceWins(unittest.TestCase):
    def test_any_8211_name_leaves_it_alone(self):
        for name in F.NV_FAST_NAMES:
            for value in ("0", "1"):
                have = {name: value}
                self.assertEqual(run(COMPACT, [RTX5080], dict(have)), have, have)

    def test_a_kqp_switch_in_force_leaves_it_alone(self):
        # the K-quant parallel defaults (KQP-TAKE) and STRATA_SM120_PERF were never measured together on one card: with any STRATA_KQP_* in force, nothing is added
        for have in ({"STRATA_KQP_PARALLEL": "1"}, {"STRATA_KQP_CUDA": "1"}, {"STRATA_KQP_CUDA": "1", "STRATA_KQP_PARALLEL": "1"}, {"STRATA_KQP_SPILL": "1"}):
            self.assertEqual(run(COMPACT, [RTX5080], dict(have)), have, have)
        for off in ({"STRATA_KQP_PARALLEL": "0"}, {"STRATA_KQP_CUDA": ""}):       # switched off: not in force
            self.assertEqual(run(COMPACT, [RTX5080], dict(off)), dict(off, STRATA_SM120_PERF="1"), off)

    def test_never_on_the_gguf_route(self):
        for name in ("qwen4-35b-a3b-ud-q4_k_xl", "qwen4-35b-a3b-gsq-rco-q3_k", "qwen4-35b-a3b-gsq-rco-iq2_s"):
            self.assertEqual(run(dict(GGUF, model_name=name), [RTX5080]), {}, name)

    def test_the_config_env_counts_the_same(self):
        cfg = dict(COMPACT, env={"STRATA_SM120_PERF": "0"})
        self.assertEqual(run(cfg, [RTX5080], dict(cfg["env"])), {"STRATA_SM120_PERF": "0"})

    def test_the_note_names_the_card_build_and_off_switch(self):
        with mock.patch.object(F, "installed_engine_version", lambda components=None: "0.1.84"), \
                mock.patch.object(F, "is_main_converted_config", lambda c, a=None: True), mock.patch("builtins.print") as shown:
            K.with_nv_fast_env(COMPACT, list(COMPACT["args"]), {}, cards=[RTX5080])
        text = " ".join(str(c.args[0]) for c in shown.call_args_list)
        self.assertIn("RTX 5080", text)
        self.assertIn("Compact", text)
        self.assertIn("STRATA_SM120_PERF=0", text)


class ServeCallsIt(unittest.TestCase):
    def test_the_engine_environment_builder_calls_it_for_qwen4_only(self):
        text = (TERMINAL / "serve" / "server.py").read_text(encoding="utf-8")
        self.assertIn("qwen4_kind.with_nv_fast_env(cfg,", text)
        _, after = text.split("if qwen4_kind.is_qwen4(cfg):", 1)
        self.assertIn("with_nv_fast_env", after.split("# #6497", 1)[0])


if __name__ == "__main__":
    unittest.main()
