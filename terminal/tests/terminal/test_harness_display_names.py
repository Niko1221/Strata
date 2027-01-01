"""#7877: the agent config (OpenCode, oh-my-pi, pi, OpenClaw ...) wrote "Qwen3.8-Flash-Next (Strata, local)" as the display name of every model the table did not list,
Qwen4-35B-A3B and Ling-3.2-Air included."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from strata_cli.launch import harness  # noqa: E402
from strata_control import dsv41_family, ling32_family, qwen4_family  # noqa: E402

URL = "http://127.0.0.1:8095"


class DisplayNames(unittest.TestCase):

    def target(self, model):
        return harness.Target(url=URL, key="k", model=model, context=131072)

    def test_every_qwen4_build_is_named_qwen4(self):
        for build in qwen4_family.ALL_BUILDS:
            name = harness._display_name(self.target(qwen4_family.model_key(build)))
            self.assertEqual(name, "Qwen4-35B-A3B (Strata, local)", build)

    def test_ling_is_named_ling_and_the_others_keep_their_names(self):
        self.assertEqual(harness._display_name(self.target(ling32_family.model_key("SQ-96"))), "Ling-3.2-Air (Strata, local)")
        self.assertEqual(harness._display_name(self.target("hy4-flash-sq-64")), "Tencent Hy4-Flash (Strata, local)")
        self.assertEqual(harness._display_name(self.target("inkling-2-mini-sq-20")), "Inkling-2-Mini (Strata, local)")
        self.assertEqual(harness._display_name(self.target("qwen3.8-flash-next-iq3_s")), "Qwen3.8-Flash-Next (Strata, local)")

    def test_the_opencode_file_for_qwen4_carries_the_name(self):
        t = self.target("qwen4-35b-a3b-balanced")
        cfg = json.loads(harness.render(harness.find("opencode"), t)["files"][0]["text"])
        self.assertEqual(cfg["providers"]["strata"]["models"]["qwen4-35b-a3b-balanced"]["name"], "Qwen4-35B-A3B (Strata, local)")

    def test_dsv41_is_named_deepseek_v41_flash(self):
        expected = "DeepSeek-V4.1-Flash-1214 (Strata, local)"
        for model in (f"{dsv41_family.TAG}gsq-rco-iq1_m", dsv41_family.MODEL_NAME, dsv41_family.FAMILY, dsv41_family.SHAPE):
            self.assertEqual(harness._display_name(self.target(model)), expected, model)
        t = self.target(f"{dsv41_family.TAG}gsq-rco-iq1_m")
        oc = json.loads(harness.render(harness.find("opencode"), t)["files"][0]["text"])
        self.assertEqual(oc["providers"]["strata"]["models"][t.model]["name"], expected)
        pi = json.loads(harness.render(harness.find("pi"), t)["files"][0]["text"])
        self.assertEqual(pi["providers"]["strata"]["models"][0]["name"], expected)


if __name__ == "__main__":
    unittest.main()
