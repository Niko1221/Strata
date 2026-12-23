"""Regression tests for splitter-split DeepSeek-V4.1-Flash GGUF wiring.

Covers:
  - gguf_preflight capturing `strata.split_role`
  - models.plan_import recognizing `split/dsv41-trunk.gguf` (even with `general.architecture == 'dflash'`)
  - models.plan_import recognizing the parent folder when original shards 2/4..7 were replaced by `split/dsv41-trunk.gguf`
  - model_scan.scan recognizing `split/dsv41-trunk.gguf` via unpinned model fallback
  - muse_dsv41.resolve_pack resolving `split/dsv41-trunk.gguf` to sibling `hakua-ds4*` pack
  - setup.dsv41_split_layout detecting the split layout and ready pack
"""
from __future__ import annotations

import importlib.util
import struct
import sys
import tempfile
import unittest
from pathlib import Path

from unittest import mock

from strata_cli import muse_dsv41
from strata_control import dsv41_sets, gguf_preflight, model_scan, models

ROOT = Path(__file__).resolve().parents[1]


def _write_minimal_gguf(path: Path, kv: dict[str, str]) -> None:
    """Write a valid GGUF v3 file with 0 tensors and string KV metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 0, len(kv)))
    for k, v in kv.items():
        kb, vb = k.encode("utf-8"), v.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kb)))
        buf.extend(kb)
        buf.extend(struct.pack("<I", 8))
        buf.extend(struct.pack("<Q", len(vb)))
        buf.extend(vb)
    pad = ((len(buf) + 31) // 32) * 32 - len(buf)
    buf.extend(b"\x00" * pad)
    path.write_bytes(bytes(buf))


def _make_split_tree(root: Path) -> dict[str, Path]:
    trunk = root / "split" / "dsv41-trunk.gguf"
    _write_minimal_gguf(
        trunk,
        {
            "general.architecture": "dflash",
            "general.name": "Src-trunk",
            "strata.split_role": "trunk",
        },
    )
    meta = root / "rebuild-src" / "00001-of-00007.gguf"
    _write_minimal_gguf(meta, {"general.architecture": "deepseek41", "general.name": "Src"})
    rebuild_trunk = root / "rebuild-src" / "dsv41-trunk.gguf"
    rebuild_trunk.hardlink_to(trunk)
    engram_main = root / "engram" / "dsv41-engram-main.gguf"
    _write_minimal_gguf(engram_main, {"general.architecture": "deepseek41", "strata.split_role": "engram"})
    engram_small = root / "engram" / "dsv41-engram.gguf"
    _write_minimal_gguf(engram_small, {"general.architecture": "deepseek41", "strata.split_role": "engram"})

    pack = root / "hakua-ds4-local-c25"
    (pack / "tokenizer").mkdir(parents=True, exist_ok=True)
    (pack / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
    (pack / "ds4.txt").write_text(
        "\n".join(
            [
                "vocab_size 129280",
                "hidden_size 5120",
                "num_hidden_layers 40",
                "n_routed_experts 384",
                "num_experts_per_tok 6",
                "eos_token_id 1",
                "format gguf",
                f"model_dir {root / 'rebuild-src'}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (pack / "tensors.txt").write_text(
        "\n".join(
            [
                "file 0 00001-of-00007.gguf",
                "file 1 dsv41-trunk.gguf",
                "file 2 ../engram/dsv41-engram-main.gguf",
                "file 3 ../engram/dsv41-engram.gguf",
                "t head.weight Q5_K 1 0 32 1 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "root": root,
        "trunk": trunk,
        "meta": meta,
        "engram_main": engram_main,
        "engram_small": engram_small,
        "pack": pack,
    }


class TestDsv41SplitWiring(unittest.TestCase):
    def test_preflight_captures_split_role(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = _make_split_tree(Path(tmp))
            info = gguf_preflight.inspect_metadata(paths["trunk"])
            self.assertEqual(info["architecture"], "dflash")
            self.assertEqual(info["split_role"], "trunk")

    def test_plan_import_recognizes_split_trunk_when_setup_tables_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = _make_split_tree(Path(tmp))
            with mock.patch.object(dsv41_sets, "tables", return_value=None):
                plan = models.plan_import(str(paths["trunk"]))
            self.assertEqual(plan["issues"], [])
            self.assertEqual((plan["candidate_selection"] or {})["model"], "IQ2_XXS-1214")

    def test_plan_import_recognizes_split_trunk_and_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = _make_split_tree(Path(tmp))
            for target in (paths["trunk"], paths["engram_small"], paths["root"]):
                plan = models.plan_import(str(target))
                self.assertEqual(plan["file_set_status"], "plausible", (target, plan["issues"]))
                self.assertEqual(plan["issues"], [])
                sel = plan["candidate_selection"]
                self.assertIsNotNone(sel)
                self.assertEqual((sel["family"], sel["model"]), ("deepseek41", "IQ2_XXS-1214"))
                self.assertEqual(sel["basis"], "dsv41_split_gguf")
                self.assertEqual(plan["model_dir"], str(paths["root"]))
                self.assertEqual(plan["already_set_up"]["pack"], str(paths["pack"]))

    def test_scan_recognizes_split_trunk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = _make_split_tree(Path(tmp))
            res = model_scan.scan(str(paths["trunk"]))
            self.assertTrue(res["ok"])
            self.assertTrue(res["builds"], res)
            self.assertEqual(res["builds"][0]["family"], "deepseek41")
            self.assertEqual(res["builds"][0]["model"], "IQ2_XXS-1214")
            self.assertEqual(res["builds"][0]["state"], "complete")

    def test_muse_dsv41_resolve_pack_from_split_trunk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = _make_split_tree(Path(tmp))
            resolved = muse_dsv41.resolve_pack(paths["trunk"], required=True)
            self.assertEqual(resolved, paths["pack"].resolve())

    def test_setup_dsv41_split_layout(self) -> None:
        spec = importlib.util.spec_from_file_location("strata_setup_test", ROOT / "setup.py")
        setup_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(setup_mod)  # type: ignore[union-attr]
        with tempfile.TemporaryDirectory() as tmp:
            paths = _make_split_tree(Path(tmp))
            info = setup_mod.dsv41_split_layout(paths["root"] / "split")
            self.assertIsNotNone(info)
            self.assertEqual(info["root"], paths["root"])
            self.assertEqual(info["ready_pack"], paths["pack"])
            self.assertEqual(info["meta"], paths["meta"])

    def test_strata_mcp_fallback_includes_glimmer_and_universal(self) -> None:
        sys.path.insert(0, str(ROOT / "tools"))
        import strata_mcp

        install_dir = Path(tempfile.mkdtemp()) / "mcp-install"
        install_dir.mkdir(parents=True)
        strata = strata_mcp.Strata(install_dir, ROOT)
        strata._setup = None
        install_def = next(d for d in strata_mcp.Tools(strata).defs() if d["name"] == "strata_install")  # install_tool_tables when setup is missing
        enum = install_def["inputSchema"]["properties"]["family"]["enum"]
        self.assertIn("glimmer", enum)
        self.assertIn("universal", enum)

    def test_strata_mcp_accepts_deepseek41_split_without_setup_tables(self) -> None:
        sys.path.insert(0, str(ROOT / "tools"))
        import strata_mcp

        with tempfile.TemporaryDirectory() as tmp:
            paths = _make_split_tree(Path(tmp))
            install_dir = Path(tmp) / "mcp-install"
            install_dir.mkdir()
            strata = strata_mcp.Strata(install_dir, ROOT)
            strata._setup = None
            tools = strata_mcp.Tools(strata)
            install_def = next(d for d in tools.defs() if d["name"] == "strata_install")
            self.assertIn("deepseek41", install_def["inputSchema"]["properties"]["family"]["enum"])
            self.assertIn("IQ2_XXS-1214", install_def["inputSchema"]["properties"]["model"]["enum"])
            hw = {"ram_gb": 128, "mac": False, "gpus": [{"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "usable": True, "vendor": "nvidia"}]}
            with mock.patch.object(strata, "hardware", return_value=hw), \
                 mock.patch.object(strata, "dsv41_visible", return_value=True), \
                 mock.patch.object(strata, "recommend", return_value={"family": "qwen", "model": "IQ2_0", "why": ""}):
                plan, argv = tools.install_plan(
                    "deepseek41", "IQ2_XXS-1214", 8192, "no", "int8",
                    None, None, None, None, None, None,
                    str(paths["root"]), prepared_beside=True,
                )
            self.assertEqual(plan["download_gb"], 0.0)
            self.assertIn("--prepared-beside-files", argv)
            self.assertEqual(argv[argv.index("--gguf-dir") + 1], str(paths["root"]))


if __name__ == "__main__":
    unittest.main()
