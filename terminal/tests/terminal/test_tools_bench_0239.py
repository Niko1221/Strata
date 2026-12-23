"""Unit tests for 0.2.39 tools & bench fixes: #10608 (protocol --config args), #10607 (agent_turns_bench ROOT/grep),
#10520 (non-Qwen bench tokenizer tolerance), and #10688 (strata_bench Linux AMD N/A fallback)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))


class ProtocolBaseArgsTest(unittest.TestCase):
    """#10608: EngineHarness carries base_args from --config into protocol mode and lets candidate flags override."""

    def test_engine_harness_merges_base_args_and_overrides(self):
        from strata_control import tune_engine

        h = tune_engine.EngineHarness(
            Path("/opt/strata"),
            {"--prefill": "1024", "--kv": "bf16"},
            base_args=["--native", "/m/trunk.gguf", "--ple-gguf", "/m/ple.gguf", "--prefill", "512", "--serve"],
        )
        argv = h._argv()
        self.assertEqual(argv[0:2], [str(Path("/opt/strata")), "--serve"])
        self.assertIn("--native", argv)
        self.assertIn("--ple-gguf", argv)
        self.assertEqual(argv.count("--serve"), 1)
        self.assertEqual(argv.count("--prefill"), 1)
        self.assertEqual(argv[argv.index("--prefill") + 1], "1024")
        self.assertEqual(argv[argv.index("--kv") + 1], "bf16")


class AgentTurnsBenchCorpusTest(unittest.TestCase):
    """#10607: agent_turns_bench resolves all 18 read_file targets from a checkout and falls back to Python grep."""

    def test_all_session_read_files_resolve_in_source_checkout(self):
        import agent_turns_bench as b

        for name, _task, steps in b.SESSIONS:
            for tool, arg, _before in steps:
                if tool == "read_file":
                    resolved = b._resolve_corpus_path(arg)
                    self.assertTrue(resolved.is_file(), f"{name}: {arg} -> {resolved}")

    def test_python_grep_fallback_when_git_grep_fails(self):
        import agent_turns_bench as b

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "sample.py").write_text("alpha = 1\nstrata_tokenizer_hit = 2\n", encoding="utf-8")
            fake_fail = mock.Mock(returncode=128, stdout="", stderr="fatal: not a git repository")
            with mock.patch.object(b, "REPO_ROOT", root), \
                    mock.patch.object(b.subprocess, "run", return_value=fake_fail):
                out = b.tool_result("grep", "strata_tokenizer_hit")
            self.assertIn("sample.py:2:strata_tokenizer_hit = 2", out)

    def test_missing_corpus_file_raises_clear_error(self):
        import agent_turns_bench as b

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with mock.patch.object(b, "ROOT", root), mock.patch.object(b, "REPO_ROOT", root):
                with self.assertRaisesRegex(FileNotFoundError, "source checkout"):
                    b.tool_result("read_file", "README.md")


class BenchStandardNonQwenTest(unittest.TestCase):
    """#10520: non-Qwen families (e.g. NemoChonk) are not marked nonconforming for Qwen 4K/16K token counts."""

    def test_nemochonk_consistent_token_counts_clear_qwen_length_mismatch(self):
        from strata_cli import bench_standard as bs

        fam = bs._non_qwen_family("nemochonk-nano-95b-a7b-ultra", {}, {})
        self.assertEqual(fam, "NemoChonk")
        records = [
            {"id": "performance-prompt-4k-r1", "case_id": "prompt-4k", "tokens": {"input_tokens": 2999}},
            {"id": "performance-prompt-4k-r2", "case_id": "prompt-4k", "tokens": {"input_tokens": 2999}},
            {"id": "performance-prompt-4k-r3", "case_id": "prompt-4k", "tokens": {"input_tokens": 3001}},
        ]
        extras = {r["id"]: {"length_outside_tolerance": True} for r in records}
        note = bs._apply_family_length_tolerance(records, extras, fam)
        self.assertIn("NemoChonk", note)
        self.assertTrue(all(not extras[r["id"]]["length_outside_tolerance"] for r in records))

    def test_qwen_model_keeps_strict_qwen_target_check(self):
        from strata_cli import bench_standard as bs

        fam = bs._non_qwen_family("qwen3.8-flash-next", {}, {})
        self.assertIsNone(fam)
        records = [{"id": "performance-prompt-4k-r1", "case_id": "prompt-4k", "tokens": {"input_tokens": 2999}}]
        extras = {"performance-prompt-4k-r1": {"length_outside_tolerance": True}}
        note = bs._apply_family_length_tolerance(records, extras, fam)
        self.assertIsNone(note)
        self.assertTrue(extras["performance-prompt-4k-r1"]["length_outside_tolerance"])


class StrataBenchLinuxAmdFallbackTest(unittest.TestCase):
    """#10688: rocm-smi returning N/A on Linux RDNA2 falls back to KFD/amdgpu.ids detection."""

    def test_rocm_smi_na_falls_back_to_tune_machine_linux_amd(self):
        import strata_bench as sb
        from strata_control import tune_machine

        def fake_run(cmd):
            if cmd[0] == "rocm-smi" and "--showproductname" in cmd:
                return "GPU[0] : Card Series: N/A\nGPU[0] : Card Model: N/A\n"
            return ""

        fake_amd = [{"name": "AMD Radeon RX 6900 XT", "vram_mib": 16384, "gfx": "gfx1030"}]
        with mock.patch.object(sb.os, "name", "posix"), \
                mock.patch.object(sb, "run_cmd", side_effect=fake_run), \
                mock.patch.object(tune_machine, "_linux_amd_gpus", return_value=fake_amd):
            info = sb.gpu_info_local()
        self.assertEqual(len(info["gpus"]), 1)
        self.assertEqual(info["gpus"][0]["name"], "AMD Radeon RX 6900 XT")
        self.assertEqual(info["gpus"][0]["vram_mib"], 16384)


if __name__ == "__main__":
    unittest.main()
