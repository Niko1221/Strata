"""serve/test_family_name.py - the API's model name per model family (NEW-MODELS-PLAN.md T0): the config's
"model_name" wins; without one, the family's ("arch": qwen4exp -> qwen3.8-flash-next, qwen35moe -> qwen3.6-35b-a3b),
and Flash-Next's for a config that names neither (every config setup wrote before).

    python -m unittest serve.test_family_name
"""
from __future__ import annotations

import unittest

from serve.server import FAMILY_MODEL_NAMES, default_model_name


class FamilyName(unittest.TestCase):
    def test_config_name_wins(self):
        self.assertEqual(default_model_name({"model_name": "qwen3.8-flash-next-q2_0", "arch": "qwen35moe"}),
                         "qwen3.8-flash-next-q2_0")

    def test_per_family(self):
        self.assertEqual(default_model_name({"arch": "qwen35moe"}), "qwen3.6-35b-a3b")
        self.assertEqual(default_model_name({"arch": "qwen4exp"}), "qwen3.8-flash-next")
        self.assertEqual(default_model_name({"arch": "deepseek41"}), "deepseek-v4.1-flash")
        self.assertEqual(default_model_name({"arch": "muse-glimmer"}), "muse-glimmer")
        self.assertEqual(default_model_name({"arch": "deepseek41"}), "deepseek-v4.1-flash-1214")

    def test_old_configs(self):
        self.assertEqual(default_model_name({}), "qwen3.8-flash-next")
        self.assertEqual(default_model_name({"arch": "something-else"}), "qwen3.8-flash-next")
        self.assertEqual(set(FAMILY_MODEL_NAMES), {"qwen4exp", "qwen35moe", "hy4-flash", "qwen4exp_q4_lite", "nemochonk", "muse-glimmer", "deepseek41"})   # nemochonk: NemoChonk-Nano-95B-A7B; muse-glimmer: Meta Muse-Glimmer 1.5; hy4-flash: the Hy4-Flash GGUF engine's config names its model; qwen4exp_q4_lite: Qwen4-35B-A3B (qwen4_family.ARCH); deepseek41: DeepSeek-V4.1-Flash-1214


if __name__ == "__main__":
    unittest.main()
