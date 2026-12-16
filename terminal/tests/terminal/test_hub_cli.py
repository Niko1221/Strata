"""`strata hub`: the parser entry and the bridge to the native Rust front end (docs/RUST_CLI.md)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_cli import cli, native_cli


class Parser(unittest.TestCase):
    def test_hub_is_in_the_grammar_and_the_help(self):
        from strata_cli import completion
        parser = cli.parser()
        help_text = parser.format_help()
        self.assertIn("hub", help_text)
        self.assertIn("Hugging Face", help_text)
        self.assertIn("hub", completion.script(parser, "bash"))


class Reference(unittest.TestCase):
    """The Python fallback has the same filters and file selection as the native command."""

    def test_list_builds_the_hugging_face_query_and_filters(self):
        import io
        from contextlib import redirect_stdout
        from strata_cli import hub as python_hub
        seen = {}

        def answer(url):
            seen["url"] = url
            return [{"id": "openbmb/MiniCPM5-15B-A2.5B-GGUF", "downloads": 2, "likes": 1, "tags": ["gguf", "minicpm5"]},
                    {"id": "AtomicChat/x", "downloads": 1, "likes": 0, "tags": []}]

        out = io.StringIO()
        with mock.patch.object(python_hub, "_get_json", side_effect=answer):
            with redirect_stdout(out):
                code = python_hub.run(["list", "--org", "openbmb", "--tag", "harness-adapter", "--gguf", "--limit", "3", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(seen["url"], "https://huggingface.co/api/models?limit=3&sort=downloads&direction=-1&author=openbmb&filter=harness-adapter&filter=gguf")
        self.assertIn("MiniCPM5-15B-A2.5B-GGUF", out.getvalue())

    def test_default_file_selection_takes_ggufs_and_adapters(self):
        from strata_cli import hub as python_hub
        files = [{"path": "README.md", "size": 1}, {"path": "model-Q4_K_M.gguf", "size": 2},
                 {"path": "adapter/adapter.gguf", "size": 3}, {"path": "adapter/adapter_config.json", "size": 4}]
        self.assertEqual([f["path"] for f in python_hub._select(files, [])],
                         ["model-Q4_K_M.gguf", "adapter/adapter.gguf", "adapter/adapter_config.json"])
        self.assertEqual([f["path"] for f in python_hub._select(files, ["adapter/*"])],
                         ["adapter/adapter.gguf", "adapter/adapter_config.json"])

    def test_download_dry_run_writes_nothing(self):
        import io
        import tempfile
        from contextlib import redirect_stdout
        from strata_cli import hub as python_hub
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(python_hub, "_get_json", return_value=[{"path": "m.gguf", "size": 10, "lfs": {"oid": "a" * 64, "size": 10}}]):
                out = io.StringIO()
                with redirect_stdout(out):
                    code = python_hub.run(["download", "org/repo", "--file", "*.gguf", "--dest", folder, "--dry-run"])
            self.assertEqual(code, 0)
            self.assertIn("Would download 1 file(s)", out.getvalue())
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_merged_download_leaves_lora_adapter_files_out(self):
        import io
        import tempfile
        from contextlib import redirect_stdout
        from strata_cli import hub as python_hub
        files = [{"path": "model-Q8_0.gguf", "size": 10, "lfs": {"oid": "a" * 64, "size": 10}},
                 {"path": "model-lora-F16.gguf", "size": 3, "lfs": {"oid": "b" * 64, "size": 3}},
                 {"path": "adapter/adapter.gguf", "size": 4, "lfs": {"oid": "c" * 64, "size": 4}},
                 {"path": "mmproj-model.gguf", "size": 2, "lfs": {"oid": "d" * 64, "size": 2}}]
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(python_hub, "_get_json", return_value=files):
                out = io.StringIO()
                with redirect_stdout(out):
                    code = python_hub.run(["download", "org/repo", "--merged", "--dest", folder, "--dry-run"])
            self.assertEqual(code, 0, out.getvalue())
            shown = out.getvalue()
            self.assertIn("Would download 2 file(s)", shown)
            self.assertIn("model-Q8_0.gguf", shown)
            self.assertIn("mmproj-model.gguf", shown)
            self.assertNotIn("lora", shown)
            self.assertNotIn("adapter/", shown)
            self.assertEqual(list(Path(folder).iterdir()), [])


class Bridge(unittest.TestCase):
    def test_the_binary_can_be_named_by_the_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / "strata-native"
            exe.write_text("#!/bin/sh\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"STRATA_RUST_CLI_BIN": str(exe)}):
                self.assertEqual(native_cli.hub_binary(), exe)

    def test_a_missing_binary_uses_the_python_reference(self):
        from strata_cli import hub as python_hub
        with mock.patch.object(native_cli, "hub_binary", return_value=None), \
                mock.patch.object(python_hub, "run", return_value=23) as run:
            code = native_cli.hub(["list"])
        self.assertEqual(code, 23)
        run.assert_called_once_with(["list"])

    def test_the_python_reference_answers_help_without_a_network_call(self):
        from strata_cli import hub as python_hub
        with mock.patch.object(python_hub, "_get_json", side_effect=AssertionError("network")):
            self.assertEqual(python_hub.run(["--help"]), 0)

    def test_main_passes_the_whole_hub_argument_vector_through_untouched(self):
        with mock.patch.object(native_cli, "hub", return_value=17) as hub:
            code = cli.main(["hub", "list", "--org", "openbmb", "--tag", "harness-adapter", "--json"])
        self.assertEqual(code, 17)
        hub.assert_called_once_with(["list", "--org", "openbmb", "--tag", "harness-adapter", "--json"])


if __name__ == "__main__":
    unittest.main()
