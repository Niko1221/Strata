"""Display names of the Qwen4 engine (owner / coordinator decision 2026-12-14, one engine, release 0.2.32).

The component id stays "strata-q4-lite" (no rename of install, update or config), but on NVIDIA, Intel and Mac no person may READ "q4-lite" / "q4_lite" as a name: the lines show the model's own name
(shape_engine.PROGRAM_TITLES, "Qwen4-35B-A3B") through shape_engine.label.  The id stays in the JSON and the details.  AMD (hip) is left alone: there strata-q4-lite is a real program and today's text stays.
"""
from __future__ import annotations

import contextlib
import io
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import qwen4_family as F  # noqa: E402
from strata_control import shape_engine as SE  # noqa: E402

LITE = re.compile(r"q4[-_ ]?lite", re.I)
NOT_AMD = ("cuda", "sycl", "metal")


def on(backend):
    return mock.patch.dict("os.environ", {"STRATA_ENGINE_BACKEND": backend})


class Labels(unittest.TestCase):
    def test_the_label_is_the_model_name_off_amd_and_the_shape_on_amd(self):
        for backend in NOT_AMD:
            with on(backend):
                self.assertEqual(SE.label("q4_lite"), "Qwen4-35B-A3B", backend)
                self.assertEqual(SE.shown("q4_lite"), "Qwen4-35B-A3B", backend)
                self.assertEqual(SE.title_of("q4_lite"), "Qwen4-35B-A3B", backend)
                self.assertEqual(SE.label("q4_lite", "A title"), "A title")                # the feed's title still wins
        with on("hip"):
            self.assertEqual(SE.label("q4_lite"), "q4_lite")
            self.assertEqual(SE.shown("q4_lite"), "q4_lite")                                # AMD: today's text
            self.assertIsNone(SE.title_of("q4_lite"))
        self.assertEqual(SE.label("q4_lite", backend="cuda"), "Qwen4-35B-A3B")
        self.assertEqual(SE.label("q4_mid"), "q4_mid")                                      # another shape: unchanged
        self.assertEqual(SE.component_id("q4_lite"), "strata-q4-lite")                      # the id stays underneath

    def test_every_approved_line_reads_without_the_id_when_it_is_given_the_label(self):
        for backend in NOT_AMD:
            with on(backend):
                name = SE.shown("q4_lite")
                for key, words in SE.WORDS.items():
                    try:
                        line = words.format(model=name, version="0.1.80", backend=backend, why="x", old="0.1.79", new="0.1.80", have="0.1.79", reason="x", folder="f")
                    except (KeyError, IndexError):
                        line = words
                    self.assertIsNone(LITE.search(line), (backend, key, line))
                self.assertIsNone(LITE.search(SE.needs_newer_words("q4_lite")), backend)


class ComponentsListing(unittest.TestCase):
    def listing(self, backend):
        from strata_cli import cli
        report = {"usable": True, "components_dir": "C:/c", "platform": "windows-x86_64", "backend": backend, "backend_source": "test", "installed": [], "problems": [],
                  "engine": {"exe": "C:/c/engine/strata.exe", "version": "0.1.80"},
                  "shapes": [{"shape": "q4_lite", "usable": True, "engine": {"exe": "C:/c/shapes/q4_lite/engine/strata.exe", "version": "0.1.80"}}], "notice": None}
        args = type("A", (), {"components_dir": None, "backend": None, "full": False, "output": "text"})()
        out = io.StringIO()
        with on(backend), mock.patch("strata_control.engine_component.status", return_value=report), mock.patch("strata_control.engine_component.cached_notice", return_value=None), contextlib.redirect_stdout(out):
            cli._components_engine(args)
        return out.getvalue()

    def test_strata_components_engine_names_the_model_off_amd(self):
        for backend in NOT_AMD:
            text = self.listing(backend)
            self.assertIn("engine for Qwen4-35B-A3B", text, backend)
            self.assertNotRegex(text.replace("shapes/q4_lite", ""), LITE)                  # (the folder path of the engine is a path, not a name)

    def test_amd_keeps_its_text(self):
        self.assertIn("engine for q4_lite", self.listing("hip"))


class EnginesAndUpdateLines(unittest.TestCase):
    """`strata components engines` (the group heading) and the lines of the update check / the cached "update available" notice: the shape is a model name off AMD, never q4_lite."""

    def engines_output(self, backend):
        from strata_cli import update_cmd
        listing = {"total_bytes": 1_100_000_000, "families": [
            {"family": "qwen", "title": "Qwen and other models", "engines": []},
            {"family": "shape:q4_lite", "shape": "q4_lite", "title": None,
             "engines": [{"version": "0.1.80", "bytes": 1_100_000_000, "backend": "cuda", "variant": "cuda13", "active": True, "newest": True, "fits": True, "why_not": None}]}]}
        args = type("A", (), {"components_command": "engines"})()
        out = io.StringIO()
        with on(backend), mock.patch("strata_control.engine_library.list_engines", return_value=listing), contextlib.redirect_stdout(out):
            update_cmd._engines_command(args, type("C", (), {})(), False, lambda *a, **k: None)
        return out.getvalue()

    def test_the_engines_listing_heads_the_group_with_the_model_name_off_amd(self):
        for backend in NOT_AMD:
            text = self.engines_output(backend)
            self.assertIn("Qwen4-35B-A3B", text, backend)
            self.assertNotRegex(text, LITE, backend)
        self.assertIn("\nq4_lite\n", self.engines_output("hip"))                              # AMD: today's text

    def test_the_cached_update_notice_names_the_model(self):
        from strata_control import engine_component as ec
        offers = {"engine": None, "app": None, "shapes": {"q4_lite": {"version": "0.1.81"}}}
        for backend in NOT_AMD:
            with on(backend), mock.patch.object(ec, "cached_offers", return_value=offers):
                notice = ec.cached_notice()
            self.assertIn("engine 0.1.81 for Qwen4-35B-A3B", notice, backend)
            self.assertNotRegex(notice, LITE, backend)
        with on("hip"), mock.patch.object(ec, "cached_offers", return_value=offers):
            self.assertIn("for q4_lite", ec.cached_notice())

    def test_the_update_check_line_names_the_model(self):
        from strata_cli import update_cmd
        report = {"feed": {"sequence": 1, "channel": "stable", "key_id": "k", "trusted_by": "builtin"}, "engine": {"installed": {"version": "0.1.80"}, "offered": {"version": "0.1.80"}, "status": "current", "download_bytes": 0},
                  "control": {"status": "current"}, "app": {"status": "current"}, "shape_engines": [{"shape": "q4_lite", "status": "current", "installed": "0.1.80", "offered": "0.1.80"}]}
        for backend in NOT_AMD:
            out = io.StringIO()
            with on(backend), contextlib.redirect_stdout(out):
                try:
                    update_cmd._print_check(report)
                except Exception:                                                              # (the lines after the shape rows need more of the report: only the shape row matters here)
                    pass
            self.assertIn("Engine for Qwen4-35B-A3B", out.getvalue(), backend)
            self.assertNotRegex(out.getvalue(), LITE, backend)


class Messages(unittest.TestCase):
    def test_the_disk_message_names_no_engine_where_there_is_none_to_stay_on(self):
        for backend in NOT_AMD:
            ok, msg = F.main_disk_check("C:/m", "Compact", free_bytes=1_000_000, backend=backend)
            self.assertFalse(ok)
            self.assertIsNone(LITE.search(msg), (backend, msg))
        ok, msg = F.main_disk_check("C:/m", "Compact", free_bytes=1_000_000, backend="hip")
        self.assertIn("strata-q4-lite", msg)                                              # AMD: today's text

    def test_the_move_command_help_names_no_q4_lite(self):
        text = (TERMINAL / "strata_cli" / "route_move_cmd.py").read_text(encoding="utf-8")
        self.assertIn('help="move an installed Qwen4-35B-A3B Compact, Balanced or Ultra from its older engine', text)


if __name__ == "__main__":
    unittest.main()
