"""#7981: every reader of a run config's context agrees with every writer (strata_control/run_context.py).

The Qwen4-35B-A3B configs are built by setup's own writers for every (source, backend) its program table names, so a
backend or a build added there is covered here without editing this file. Before the fix the app's model list read the
context of every Qwen4 config as nothing (it looked for --ctx), so the app took the installed context for 0 and every
Load of an installed Qwen4 model ran the installer again.
"""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import setup
from strata_cli.launch import cmd as launch_cmd
from strata_control import models, qwen4_family as q, run_context

ROOT = Path(__file__).resolve().parents[2]
CTX = 131072


def qwen4_configs(ctx: int = CTX) -> dict[str, dict]:
    """The run config arguments setup writes for every Qwen4-35B-A3B build on every backend its program table names."""
    folder = Path("/data/models/qwen4-35b-a3b")
    ple = folder / "Qwen4-35B-A3B-PLE-Q4.gguf"
    out = {}
    for (source, backend), program in q.PROGRAM_BY_SOURCE_BACKEND.items():
        builds = q.GGUF_BUILDS if source == "gguf" else q.BUILDS
        for build in builds:
            if source == "gguf":
                args = q.gguf_engine_args(folder / "trunk40.gguf", folder / "shard-2.gguf", ctx=ctx, backend=backend)
            elif backend == "metal":
                args = q.metal_engine_args(q.metal_paths(folder, build), ple, ctx=ctx, vision=True, build=build)
            else:
                args = q.engine_args(folder / f"Qwen4-35B-A3B-{build}.strata", ple=ple, ctx=ctx, backend=backend)
            out[f"{build} / {backend} ({program})"] = {"arch": q.ARCH, "backend": backend, "exe": q.exe_reference(build, backend),
                                                      "model_name": f"qwen4-35b-a3b-{build.lower()}", "args": args}
    return out


def other_family_configs(ctx: int = CTX) -> dict[str, dict]:
    """The other engines' spellings: their writers where those are plain functions, else the line setup writes."""
    ling_args, _ = setup.ling32_engine_args(types.SimpleNamespace(), 48.0, 48.0, True, ctx, backend="metal")
    return {
        "Ling-3.2-Air (setup.ling32_engine_args)": {"arch": "ling32", "args": ["--model", "/d/ling.strata", *ling_args]},
        "Inkling-2-Mini (setup.build_inkling_import_args)": {"arch": "inkling2_loop", "args": setup.build_inkling_import_args("/d/i.strata", max_context=ctx)},
        "Hy4-Flash GGUF (hy4_flash.config)": {"arch": "hy4-flash", "args": ["--native", "/d/h.gguf", "--pack", "/d/p", "--context", str(ctx)]},
        "Hy4-Flash .strata (setup step 7)": {"arch": "hy4flash", "args": ["--native", "/d/h.strata", "--engram", "/d/e", "--max-context", str(ctx)]},
        "Flash-Next (setup_config)": {"args": ["--pack", "/d/p", "--native", "/d/f.gguf", "--max-context", str(ctx)]},
    }


class Reader(unittest.TestCase):
    def test_every_qwen4_build_on_every_backend_reads_back_its_context(self):
        configs = qwen4_configs()
        self.assertGreaterEqual(len(configs), 12, "Compact/Balanced/Ultra on four backends and the GGUF builds")
        spellings = set()
        for name, cfg in configs.items():
            with self.subTest(name):
                spellings.add(run_context.context_flag(cfg))
                self.assertEqual(run_context.context_tokens(cfg), CTX)
        self.assertEqual(spellings, {"--max-context", "--max-ctx"}, "both of Qwen4's programs are covered")

    def test_every_other_engine_reads_back_its_context(self):
        for name, cfg in other_family_configs().items():
            with self.subTest(name):
                self.assertEqual(run_context.context_tokens(cfg), CTX)

    def test_each_spelling_reads_without_an_architecture(self):
        for flag in run_context.CONTEXT_FLAGS:
            with self.subTest(flag):
                self.assertEqual(run_context.context_tokens({"args": ["--native", "m.gguf", flag, "65536"]}), 65536)

    def test_the_architectures_own_spelling_is_tried_first(self):
        both = ["--max-context", "4096", "--context", "8192", "--ctx", "2048"]
        self.assertEqual(run_context.context_tokens({"arch": "hy4-flash", "args": both}), 8192)
        self.assertEqual(run_context.context_tokens({"arch": "ling32", "args": both}), 2048)
        self.assertEqual(run_context.context_tokens({"arch": q.ARCH, "args": both}), 4096)

    def test_a_flag_without_a_usable_value_is_no_context(self):
        for value in (["--max-context"], ["--max-context", ""], ["--max-context", "-1"], ["--max-context", "0"], ["--max-context", "32k"],
                      ["--max-context", "16777217"], ["--max-context", "１２８"], ["--max-context", "--kv", "int8"]):
            with self.subTest(value):
                self.assertIsNone(run_context.context_tokens({"args": value}))
        self.assertEqual(run_context.context_tokens({"args": ["--max-ctx", "16777216"]}), 16_777_216)

    def test_a_config_without_arguments_has_no_context(self):
        for cfg in ({}, {"args": None}, {"args": "--max-context 4096"}, {"args": []}, {"args": ["--native", "m.gguf"]}):
            with self.subTest(cfg):
                self.assertIsNone(run_context.context_tokens(cfg))
                self.assertIsNone(run_context.context_flag(cfg))

    def test_the_arguments_are_read_as_text(self):
        self.assertEqual(run_context.context_tokens({"args": ["--max-ctx", 32768]}), 32768)


class Readers(unittest.TestCase):
    """The places that read a run config's context all go through run_context."""

    def write(self, folder: Path, name: str, cfg: dict) -> Path:
        path = folder / f"strata-{name}.json"
        path.write_text(json.dumps({"exe": "component:strata-q4-lite", "tokenizer": str(folder / "tokenizer"), "port": 8080, **cfg}), encoding="utf-8")
        return path

    def test_the_apps_model_list_reads_every_qwen4_config(self):
        """The row the app compares with the chosen context at Load (native-control.mjs: context_tokens ?? 0)."""
        with tempfile.TemporaryDirectory() as d:
            for i, cfg in enumerate(qwen4_configs().values()):
                self.write(Path(d), f"qwen4-35b-a3b-case{i}", cfg)
            rows = models.list_installed(d)["models"]
        self.assertEqual(len(rows), len(qwen4_configs()))
        self.assertEqual({r["context_tokens"] for r in rows}, {CTX})

    def test_the_apps_model_list_still_reads_the_other_engines(self):
        with tempfile.TemporaryDirectory() as d:
            for i, cfg in enumerate(other_family_configs().values()):
                self.write(Path(d), f"other-case{i}", cfg)
            rows = models.list_installed(d)["models"]
        self.assertEqual({r["context_tokens"] for r in rows}, {CTX})

    def test_setup_reads_back_the_context_of_a_qwen4_strata_tier_on_cuda(self):
        """setup.choices_from_config read --max-context or --ctx, so a .strata tier's --max-ctx came back as no context."""
        cfg = qwen4_configs()["Compact / cuda (strata-q4-lite)"]
        with tempfile.TemporaryDirectory() as d:
            got = setup.choices_from_config(self.write(Path(d), "qwen4-35b-a3b-compact", cfg))
        self.assertEqual((got["family"], got["model"], got["context"]), ("qwen4-35b-a3b", "Compact", CTX))

    def test_setup_still_reads_back_a_flash_next_and_a_hy4_gguf_config(self):
        with tempfile.TemporaryDirectory() as d:
            fn = setup.choices_from_config(self.write(Path(d), "iq3_xxs", {"args": ["--native", "x.gguf", "--max-context", "32768"]}))
            hy4 = setup.choices_from_config(self.write(Path(d), "hy4-flash-q4_k_m_mtp_q8_0", {"arch": "hy4-flash", "args": ["--native", "x.gguf", "--context", "65536"]}))
        self.assertEqual(fn["context"], 32768)
        self.assertEqual(hy4["context"], 65536)

    def test_the_launch_info_reads_qwen4_and_ling_contexts(self):
        """`strata connect` and the monitor's Connect view (strata_cli/launch/cmd.py launch_info)."""
        self.assertEqual(launch_cmd._cfg_context(qwen4_configs()["Ultra / hip (strata-q4-lite)"]), CTX)
        self.assertEqual(launch_cmd._cfg_context(other_family_configs()["Ling-3.2-Air (setup.ling32_engine_args)"]), CTX)

    def test_controls_model_description_reads_a_qwen4_strata_tier(self):
        """tools/strata_mcp.py describe_config: the context the app's Models page shows for an installed model."""
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            install = base / "install"
            install.mkdir()
            spec = importlib.util.spec_from_file_location("strata_mcp_for_context", ROOT / "tools" / "strata_mcp.py")
            mcp = importlib.util.module_from_spec(spec)
            with mock.patch.dict(os.environ, {"STRATA_CONTROL_INSTALL": "1", "STRATA_INSTALL_DIR": str(install),
                                              "STRATA_SETTINGS_FILE": str(base / "no-settings.json")}):
                spec.loader.exec_module(mcp)
                s = mcp.Strata(install, ROOT)
                for name, cfg in (("qwen4-35b-a3b-balanced", qwen4_configs()["Balanced / sycl (strata-q4-lite)"]),
                                  ("qwen4-35b-a3b-ud-q4_k_xl", qwen4_configs()["UD-Q4_K_XL / cuda (strata)"])):
                    with self.subTest(name):
                        self.assertEqual(s.describe_config(self.write(install, name, cfg))["context"], CTX)

    def test_the_server_reads_the_context_before_the_engine_says_it(self):
        """serve/server.py StrataEngine.max_context until the READY line (no process: lazy). Ling's --ctx read as the 4096 fallback."""
        from serve.server import StrataEngine
        for args, want in ((["--model", "l.strata", "--ctx", "8192"], 8192), (q.engine_args("/d/Q.strata", ctx=262144, backend="cuda"), 262144),
                           (["--native", "f.gguf", "--max-context", "65536"], 65536), (["--native", "h.gguf", "--context", "32768"], 32768),
                           (["--native", "f.gguf"], 4096)):
            with self.subTest(args):
                self.assertEqual(StrataEngine("missing-executable", args, lazy=True).max_context, want)


if __name__ == "__main__":
    unittest.main()
