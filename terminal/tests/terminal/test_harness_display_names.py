"""#7877: the agent config (OpenCode, oh-my-pi, pi, OpenClaw ...) wrote "Qwen3.8-Flash-Next (Strata, local)" as the display name of every model the table did not list,
Qwen4-35B-A3B and Ling-3.2-Air included. The names are bin/strata's (terminal/crates/strata-connect); the model keys are the Python families': this
checks that every key the families make gets its family's name."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from strata_control import ling32_family, native_helpers, qwen4_family  # noqa: E402

URL = "http://127.0.0.1:1"


def opencode_name(model: str) -> str:
    done = subprocess.run([str(native_helpers.launcher()), "connect", "opencode", "--url", URL, "--model", model, "--context", "128k",
                           "--output", "json"], capture_output=True, text=True, timeout=60)
    config = json.loads(json.loads(done.stdout)["files"][0]["text"])
    return config["providers"]["strata"]["models"][model]["name"]


class DisplayNames(unittest.TestCase):
    def test_every_qwen4_build_is_named_qwen4(self):
        for build in qwen4_family.ALL_BUILDS:
            self.assertEqual(opencode_name(qwen4_family.model_key(build)), "Qwen4-35B-A3B (Strata, local)", build)

    def test_ling_is_named_ling(self):
        self.assertEqual(opencode_name(ling32_family.model_key("SQ-96")), "Ling-3.2-Air (Strata, local)")


if __name__ == "__main__":
    unittest.main()
