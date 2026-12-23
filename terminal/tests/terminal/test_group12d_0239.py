"""Unit tests for 0.2.39 Group 12D fixes: #10610 (sources.json prose-vs-switch), #10593 (RX 7900 GRE exact default),
#10591 (pre-download AVX2 ISA warning & Older CPUs docs), #10699 (--retune forwarded to TUI),
#10274 (STRATA_NO_AUTO_UPDATE opt-out & SAFETY.md), #10788 (shapes-only generic engine hint), #10514 (--vision cpu)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
REPO = TERMINAL.parent
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))


class SourcesJsonProseConsistencyTest(unittest.TestCase):
    """#10610: every terminal/data/*-sources.json note must agree with its `released` switch."""

    STALE_WHEN_RELEASED = ("false (now:", "still private", "not finished", "to be confirmed when its upload ends")

    def test_all_sources_json_notes_agree_with_released_switch(self):
        files = sorted((TERMINAL / "data").glob("*-sources.json"))
        self.assertTrue(files, "expected *-sources.json files under terminal/data")
        checked = 0
        for path in files:
            with self.subTest(file=path.name):
                data = json.loads(path.read_text(encoding="utf-8"))
                if "released" not in data:
                    continue
                checked += 1
                note = str(data.get("note") or "").lower()
                if data["released"] is True:
                    for stale in self.STALE_WHEN_RELEASED:
                        self.assertNotIn(stale, note, f"{path.name} has released=true but stale note containing {stale!r}")
        self.assertGreaterEqual(checked, 3)


class Rdna3GreExactDefaultTest(unittest.TestCase):
    """#10593: RX 7900 GRE (gfx1100, mp=40, 16 GB) must NOT get default STRATA_RDNA23_EXACT."""

    def test_rx_7900_gre_is_excluded_while_rx_7900_xtx_keeps_exact_default(self):
        from strata_control import engine_component as ec, qwen4_family as F

        gre = [{"arch": "gfx1100", "cus": 40, "name": "AMD Radeon RX 7900 GRE", "vram_gb": 15.98}]
        xtx = [{"arch": "gfx1100", "cus": 48, "name": "AMD Radeon RX 7900 XTX", "vram_gb": 24.0}]
        with mock.patch.object(F, "engine_has", return_value=True), \
                mock.patch.object(F, "_on_windows", return_value=False):
            with mock.patch.object(ec, "hip_cards_present", return_value=gre):
                self.assertEqual(F.exact_default_env("hip", env={}, archs=["gfx1100"]), {})
            with mock.patch.object(ec, "hip_cards_present", return_value=xtx):
                self.assertEqual(F.exact_default_env("hip", env={}, archs=["gfx1100"]), F.RDNA23_EXACT_ENV)


class CpuIsaPreDownloadCheckTest(unittest.TestCase):
    """#10591: pre-AVX2 x86-64 CPUs trigger a clear warning before downloading, and docs/INSTALL.md documents Older CPUs."""

    def test_ivy_bridge_linux_cpuinfo_warns_and_haswell_passes(self):
        from strata_cli.launch import settings as S

        ivy = "processor\t: 0\nmodel name\t: Intel(R) Xeon(R) CPU E5-2697 v2\nflags\t\t: fpu sse4_2 avx f16c\n"
        haswell = "processor\t: 0\nflags\t\t: fpu sse4_2 avx avx2 fma f16c\n"
        notices_ivy = S.check_cpu_isa(platform_name="linux", machine="x86_64", cpuinfo=ivy)
        self.assertEqual(len(notices_ivy), 1)
        self.assertIn("AVX2", notices_ivy[0].text)
        self.assertIn("Older CPUs", notices_ivy[0].next)
        self.assertEqual(S.check_cpu_isa(platform_name="linux", machine="x86_64", cpuinfo=haswell), [])
        self.assertEqual(S.check_cpu_isa(platform_name="darwin", machine="arm64"), [])
        self.assertEqual(S.check_cpu_isa(platform_name="darwin", machine="x86_64"), [])   # raised NameError

    def test_install_md_documents_older_cpus_section(self):
        text = (REPO / "docs" / "INSTALL.md").read_text(encoding="utf-8")
        self.assertIn("## Older CPUs", text)
        self.assertIn("STRATA_ISA_FLOOR", text)


class ShapeEngineAutoUpdateOptOutTest(unittest.TestCase):
    """#10274: STRATA_NO_AUTO_UPDATE=1 skips automatic launch-time shape engine updates while keeping installed engine."""

    def test_no_auto_update_env_returns_installed_engine_without_network(self):
        from strata_control import shape_engine

        fake_found = mock.Mock(exe=Path("/installed/strata-q4-lite"))
        with mock.patch.dict(os.environ, {"STRATA_NO_AUTO_UPDATE": "1"}), \
                mock.patch.object(shape_engine, "newest_version", return_value="0.1.84"), \
                mock.patch.object(shape_engine, "find", return_value=fake_found), \
                mock.patch("strata_control.updater.open_feed", side_effect=AssertionError("must not fetch feed")):
            exe = shape_engine.ensure("q4_lite", "https://example.invalid/feed.json",
                                      components=Path("/c"), hardware={"platform": "linux-x86_64"}, automatic=True)
        self.assertEqual(exe, Path("/installed/strata-q4-lite"))

    def test_safety_md_documents_shape_engine_auto_update_and_opt_out(self):
        text = (REPO / "docs" / "SAFETY.md").read_text(encoding="utf-8")
        self.assertIn("STRATA_NO_AUTO_UPDATE=1", text)


class ShapesOnlyEngineHintTest(unittest.TestCase):
    """#10788: missing generic engine when shapes/* exists hints `strata update --want-engine`."""

    def test_shapes_only_components_dir_mentions_want_engine(self):
        from strata_control import engine_component as ec

        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            (base / "shapes" / "q4_lite" / "engine" / "0.1.84-windows-x86_64-cuda-cuda13").mkdir(parents=True)
            with self.assertRaises(ec.EngineMissing) as ctx:
                ec.resolve(base)
            self.assertIn("the component folder holds no engine package", str(ctx.exception))
            self.assertIn("strata update --want-engine", str(ctx.exception))


class VisionCpuPersistenceTest(unittest.TestCase):
    """#10514: --vision cpu must resolve to gpu=False regardless of VRAM size."""

    def test_vision_cpu_flag_forces_cpu_even_on_24gb_card(self):
        from strata_control import vision_reader

        self.assertEqual(vision_reader.wanted("cpu", 24.0, "nvidia", unified=False), "cpu")
        self.assertEqual(vision_reader.wanted("cpu", 32.0, "amd", unified=True), "cpu")
        self.assertEqual(vision_reader.wanted("gpu", 12.0, "nvidia", unified=False), "gpu")


class LaunchRetuneForwardingTest(unittest.TestCase):
    """#10699: `strata launch --retune` forwards retune=True to run_tui when opening screens."""

    def test_cmd_passes_retune_to_run_tui(self):
        src = (TERMINAL / "strata_cli" / "launch" / "cmd.py").read_text(encoding="utf-8")
        self.assertIn("retune=bool(getattr(a, \"retune\", False))", src)


if __name__ == "__main__":
    unittest.main()
