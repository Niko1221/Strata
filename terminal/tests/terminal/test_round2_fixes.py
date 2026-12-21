"""Regression tests for Round 2 fixes: qwen4_direct hard-link/experts safety, models import sort/alias/dedup, and runner Loop repair."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
TERM = HERE.parents[1]
if str(TERM) not in sys.path:
    sys.path.insert(0, str(TERM))
if str(TERM / "tools") not in sys.path:
    sys.path.insert(0, str(TERM / "tools"))

import qwen4_direct  # noqa: E402
from strata_cli.launch import runner, settings as S  # noqa: E402
from strata_control import models, qwen4_family as q4  # noqa: E402


class TestQwen4DirectSafety(unittest.TestCase):
    def test_map_write_preserves_hardlinked_base_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_dense = root / "base_dense.bin"
            base_dense.write_bytes(b"ORIGINAL_BASE_WEIGHTS" * 10)
            out_dense = root / "dense.bin"
            os.link(base_dense, out_dense)

            class _FakeMM:
                size = 123

            m = qwen4_direct.Map(out_dense, root / "model.gguf", _FakeMM())
            m.size = 64
            m.write()

            self.assertEqual(base_dense.read_bytes(), b"ORIGINAL_BASE_WEIGHTS" * 10)
            self.assertTrue(out_dense.read_text(encoding="utf-8").startswith(qwen4_direct.MAGIC))

    def test_write_pack_refuses_stale_experts_bin(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out / "experts.bin").write_bytes(b"stale")
            fake_model = mock.Mock()
            fake_model.files = [mock.Mock(metadata={})]
            with mock.patch.object(qwen4_direct.P, "expert_layout", return_value=([], "ok\n", 0, 0)):
                rc = qwen4_direct.write_pack(fake_model, out / "src.gguf", None, out)
            self.assertEqual(rc, 1)
            self.assertEqual((out / "experts.bin").read_bytes(), b"stale")


class TestRunnerLoopRepair(unittest.TestCase):
    def test_missing_configured_loop_adapter_triggers_repair(self):
        with tempfile.TemporaryDirectory() as td:
            missing_path = Path(td) / "Qwen4-35B-A3B-Loop.safetensors"
            cfg = {
                "backend": "cuda",
                "args": ["--model", str(Path(td) / "model.gguf"), "--loop-adapter", str(missing_path)],
                q4.LOOP_CONFIG_KEY: str(missing_path),
            }
            ls = S.LaunchSettings(family=q4.FAMILY, loop="on")
            with (
                mock.patch.object(q4, "build_of_config", return_value="UD-Q4_K_XL"),
                mock.patch.object(q4, "loop_ready", return_value=True),
                mock.patch.object(q4, "find_file", return_value=None),
            ):
                self.assertTrue(runner.qwen4_loop_adapter_missing(cfg, ls))

            missing_path.write_bytes(b"x" * 16)
            with (
                mock.patch.dict(q4.FILES, {q4.LOOP_FILE: (16, "0" * 64)}, clear=False),
                mock.patch.object(q4, "build_of_config", return_value="UD-Q4_K_XL"),
                mock.patch.object(q4, "loop_ready", return_value=True),
            ):
                self.assertFalse(runner.qwen4_loop_adapter_missing(cfg, ls))


class TestModelsImportOrderingAndSafety(unittest.TestCase):
    def _fake_header(self, path: Path) -> dict:
        return {"name": path.name, "bytes": path.stat().st_size, "path": str(path)}

    def test_ple_table_sorting_keeps_trunk_first(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            trunk = d / "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
            table = d / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
            trunk.write_bytes(b"T" * 100)
            table.write_bytes(b"P" * 100)

            inspected_order = []

            def fake_inspect(p: Path) -> dict:
                inspected_order.append(p.name)
                if p == trunk:
                    return {
                        "architecture": "qwen4exp",
                        "tokenizer_model": "gpt2",
                        "tokenizer_tokens_present": True,
                        "tokenizer_merges_present": True,
                        "expert_tensor_types": [],
                        "tensor_count_scanned": 10,
                        "payload_bytes_required": 0,
                    }
                return {
                    "architecture": None,
                    "tokenizer_model": None,
                    "tokenizer_tokens_present": False,
                    "tokenizer_merges_present": False,
                    "expert_tensor_types": [],
                    "tensor_count_scanned": 1,
                    "payload_bytes_required": 0,
                }

            with (
                mock.patch.object(models, "_is_ple_table", side_effect=lambda p: p == table),
                mock.patch.object(models, "_gguf_header", side_effect=self._fake_header),
                mock.patch.object(models, "inspect_metadata", side_effect=fake_inspect),
            ):
                plan = models.plan_import(str(d))
            self.assertEqual(inspected_order[0], trunk.name)
            self.assertNotIn("unsupported_or_missing_architecture", plan["issues"])

    def test_selecting_shard1_discovers_standalone_ple_table(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            trunk = d / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
            table = d / "Qwen4-35B-A3B-ngram-Q8_0.gguf"
            trunk.write_bytes(b"T" * 100)
            table.write_bytes(b"P" * 100)

            def fake_inspect(p: Path) -> dict:
                if p == trunk:
                    return {
                        "architecture": "qwen4exp",
                        "tokenizer_model": "gpt2",
                        "tokenizer_tokens_present": True,
                        "tokenizer_merges_present": True,
                        "expert_tensor_types": [],
                        "tensor_count_scanned": 10,
                        "payload_bytes_required": 0,
                    }
                return {
                    "architecture": None,
                    "tokenizer_model": None,
                    "tokenizer_tokens_present": False,
                    "tokenizer_merges_present": False,
                    "expert_tensor_types": [],
                    "tensor_count_scanned": 1,
                    "payload_bytes_required": 0,
                }

            with (
                mock.patch.object(models, "_is_ple_table", side_effect=lambda p: p == table),
                mock.patch.object(models, "_gguf_header", side_effect=self._fake_header),
                mock.patch.object(models, "inspect_metadata", side_effect=fake_inspect),
            ):
                plan = models.plan_import(str(trunk))
            self.assertNotIn("incomplete_or_invalid_shard_set", plan["issues"])

    def test_duplicate_physical_shard_is_flagged(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            s1 = d / "Model-00001-of-00002.gguf"
            s2 = d / "Model-00002-of-00002.gguf"
            s1.write_bytes(b"X" * 64)
            os.link(s1, s2)
            with (
                mock.patch.object(models, "_is_ple_table", return_value=False),
                mock.patch.object(models, "_gguf_header", side_effect=self._fake_header),
                mock.patch.object(models, "inspect_metadata", return_value={
                    "architecture": "qwen4exp",
                    "tokenizer_model": "gpt2",
                    "tokenizer_tokens_present": True,
                    "tokenizer_merges_present": True,
                    "expert_tensor_types": [],
                    "tensor_count_scanned": 1,
                    "payload_bytes_required": 0,
                }),
            ):
                plan = models.plan_import(str(d))
            self.assertTrue(any(x.startswith("duplicate_physical_shard:") for x in plan["issues"]))


if __name__ == "__main__":
    unittest.main()
