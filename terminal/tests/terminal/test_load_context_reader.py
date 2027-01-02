"""W1-14 (owner: "Load just loads"): both readers of a run config's context (strata_control/models.py `context_word`, tools/strata_mcp.py `describe_config`) read the Qwen4 .strata tiers' `--max-ctx`.

The app's Models page sends the `load` operation only when the context it shows equals the installed model's.  Control read a Qwen4-35B-A3B config's context as `--ctx` only, so a Compact written with
`--max-ctx 131072` (every one: qwen4_family.STRATA_BUILD_FLAGS) had NO context in the app, the comparison was false, and every Load model of an installed tier ran the setup again (and fetched a newer engine).
The config below is the one Control 0.1.78 (the 0.2.29 app) writes; the other families are as they always were."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from strata_control import models  # noqa: E402
import strata_mcp  # noqa: E402

FOLDER = "C:/Strata-data/models/qwen4-35b-a3b"
COMPACT_V2 = {                                           # Control 0.1.78: `strata launch` / the app's install of the Compact tier
    "exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "port": 8080,
    "args": ["--model", f"{FOLDER}/Qwen4-35B-A3B-Compact.strata", "--ple-gguf", f"{FOLDER}/Qwen4-35B-A3B-PLE-Q8_0.gguf", "--max-ctx", "131072", "--kv", "int8"],
    "state_epoch": 1}
CASES = (
    ("the .strata Compact (--max-ctx)", COMPACT_V2, 131072),
    ("a Qwen4 GGUF build (--max-context)", {"arch": "qwen4exp_q4_lite", "args": ["--native", "x/trunk40.gguf", "--max-context", "65536"]}, 65536),
    ("a Qwen4 config that spells it --ctx", {"arch": "qwen4exp_q4_lite", "args": ["--ctx", "32768"]}, 32768),
    ("Ling-3.2-Air (--ctx)", {"arch": "ling32", "args": ["--ctx", "32768"]}, 32768),
    ("Hy4-Flash (--context)", {"arch": "hy4-flash", "args": ["--context", "16384"]}, 16384),
    ("Flash-Next (--max-context)", {"arch": "qwen3.8-flash-next", "args": ["--max-context", "32768"]}, 32768),
    ("a Qwen4 config that names no context", {"arch": "qwen4exp_q4_lite", "args": ["--kv", "int8"]}, None),
    ("Ling with a --max-ctx it does not use", {"arch": "ling32", "args": ["--max-ctx", "4096"]}, None),
)


class Readers(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.root = Path(self.td.name) / "install"
        self.root.mkdir()
        self.s = strata_mcp.Strata(self.root, ROOT)

    def control_reads(self, cfg: dict):
        word = models.context_word(cfg, cfg["args"])
        return int(word) if isinstance(word, str) and word.isdecimal() else None

    def app_row_reads(self, cfg: dict):
        path = self.root / "strata-x.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return self.s.describe_config(path)["context"]

    def test_the_real_0_2_29_compact_has_its_context_from_both_readers(self):
        self.assertEqual(self.control_reads(COMPACT_V2), 131072)
        self.assertEqual(self.app_row_reads(COMPACT_V2), 131072)

    def test_every_family_reads_as_it_always_did_and_the_two_readers_agree(self):
        for label, cfg, want in CASES:
            with self.subTest(label):
                self.assertEqual(self.control_reads(cfg), want)
                self.assertEqual(self.app_row_reads(cfg), want)

    def test_the_table_of_flags(self):
        self.assertEqual(models.context_flags("qwen4exp_q4_lite"), ("--max-ctx", "--max-context", "--ctx"))
        self.assertEqual(models.context_flags("ling32"), ("--ctx",))
        self.assertEqual(models.context_flags("hy4-flash"), ("--context",))
        self.assertEqual(models.context_flags("anything-else"), ("--max-context",))
        self.assertEqual(models.context_flags(None), ("--max-context",))


if __name__ == "__main__":
    unittest.main()
