"""Tests for #10827 / #11095 / #11110: shape engines never receive unsupported --prompt-cache-spread, and
engine_binary() expands component:... references so engine_has_text() probes the real binary."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import server as SRV
from serve.server_parts import engines as ENG
from strata_cli.launch import runner as R, settings as S
from strata_control import tune_knobs


class ShapeEnginePromptCacheSpreadTests(unittest.TestCase):
    """No shape engine (dsv41, glimmer/muse, nemochonk, hy4, ling32, inkling) accepts --prompt-cache-spread."""

    SHAPE_CASES = (
        ("dsv41", "deepseek41", {
            "exe": "component:strata-dsv41",
            "arch": "deepseek41",
            "args": ["--model", "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S.gguf", "--ctx", "131072"],
        }),
        ("glimmer", "glimmer", {
            "exe": "component:strata-glimmer",
            "arch": "muse-glimmer",
            "args": ["--model", "Muse-Glimmer-1.5-30B.gguf", "--ctx", "131072"],
        }),
        ("nemochonk", "nemochonk", {
            "exe": "component:strata-nemochonk",
            "arch": "nemochonk",
            "args": ["--model", "NemoChonk-95B.gguf", "--ctx", "131072"],
        }),
        ("hy4", "hy4-flash", {
            "exe": "component:strata-hy4",
            "arch": "hy4-flash",
            "args": ["--native", "Hy4-Flash.strata", "--max-context", "131072"],
        }),
        ("ling32", "ling-3.2-air", {
            "exe": "component:strata-ling32",
            "arch": "ling32",
            "args": ["--model", "Ling-3.2-Air.strata", "--ctx", "131072"],
        }),
        ("inkling", "inkling-2-mini", {
            "exe": "component:strata-inkling",
            "arch": "inkling-2-mini",
            "args": ["--native", "Inkling-2-Mini.strata", "--max-context", "131072"],
        }),
    )

    def test_derive_config_omits_prompt_cache_spread_for_every_shape_engine(self):
        for label, family, base in self.SHAPE_CASES:
            with self.subTest(engine=label):
                derived = R.derive_config(
                    dict(base),
                    S.LaunchSettings(family=family),
                    bool_flags=tune_knobs.BOOL_FLAGS,
                )
                self.assertNotIn("--prompt-cache-spread", derived["args"])

    def test_derive_config_omits_prompt_cache_spread_for_dsv41_by_arch_and_exe_without_family(self):
        for base in (
            {"exe": "component:strata-dsv41", "args": ["--model", "ds.gguf"]},
            {"exe": "/opt/strata/strata-dsv41", "args": ["--model", "ds.gguf"]},
            {"arch": "deepseek41", "args": ["--model", "ds.gguf"]},
            {"arch": "deepseek-v4.1-flash", "args": ["--model", "ds.gguf"]},
        ):
            with self.subTest(base=base):
                derived = R.derive_config(dict(base), S.LaunchSettings(), bool_flags=tune_knobs.BOOL_FLAGS)
                self.assertNotIn("--prompt-cache-spread", derived["args"])

    def test_server_engine_args_strips_saved_prompt_cache_spread_for_every_shape_engine(self):
        for label, _family, base in self.SHAPE_CASES:
            with self.subTest(engine=label):
                cfg = {
                    **base,
                    "args": [*base["args"], "--prompt-cache-spread"],
                    "user_args": ["--prompt-cache-spread"],
                }
                got = SRV.engine_args(cfg, announce=False)
                self.assertNotIn("--prompt-cache-spread", got)

    def test_flash_next_keeps_prompt_cache_spread_default(self):
        qwen_base = {
            "exe": "component:strata-engine",
            "arch": "qwen3.5",
            "args": ["--native", "qwen.gguf", "--max-context", "32768"],
        }
        derived = R.derive_config(qwen_base, S.LaunchSettings(), bool_flags=tune_knobs.BOOL_FLAGS)
        self.assertIn("--prompt-cache-spread", derived["args"])

    def test_engine_binary_expands_component_reference_for_feature_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = Path(tmp) / "strata-dsv41"
            fake_bin.write_bytes(b"strata-dsv41 usage --model --engram")
            with mock.patch.object(ENG.engine_component, "expand", return_value=fake_bin) as m_exp:
                got = ENG.engine_binary("component:strata-dsv41", {"exe": "component:strata-dsv41"})
                self.assertEqual(got, str(fake_bin))
                m_exp.assert_called_once()
                self.assertIs(SRV.engine_has_text(got, b"--prompt-cache-spread"), False)
                self.assertIs(SRV.engine_has_text(got, b"--engram"), True)


if __name__ == "__main__":
    unittest.main()
