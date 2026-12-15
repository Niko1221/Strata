"""The models screen of `strata launch` for an installed Qwen4-35B-A3B Compact or Balanced that is still the v2 file: it says "Update available: v3", the v2 file keeps working, and `u` runs the update
(strata_cli/tier_update_cmd.py, the same code the app's Update button runs) after a question."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from strata_cli import tier_update_cmd
from strata_cli.launch import settings as S
from tests.terminal.launch_support import text_of
from tests.terminal.test_launch_tui import Base, make_ctx, press


def flat(app) -> str:
    return " ".join(text_of(app).split())


async def on_compact(app, pilot) -> None:
    """The model screen, with the cursor on Qwen4-35B-A3B Compact."""
    await press(pilot, "enter")
    app.screen.menu().select(("qwen4-35b-a3b", "Compact"))
    app.screen.paint()
    await pilot.pause(0.2)


class V3UpdateOnTheModelScreen(Base):
    def setUp(self):
        super().setUp()
        p = mock.patch.dict(os.environ, {"STRATA_QWEN4_SHOW": "1"})
        p.start()
        self.addCleanup(p.stop)

    def ctx_with_update(self, update=True):
        ctx = make_ctx(settings=S.LaunchSettings(family="qwen4-35b-a3b", model="Compact"))
        row = next(r for r in ctx.rows if r.family == "qwen4-35b-a3b" and r.model == "Compact")
        row.update, row.installed = update, True
        return ctx, row

    def test_the_screen_offers_the_update_and_says_the_old_file_keeps_working(self):
        ctx, row = self.ctx_with_update()

        async def case(app, pilot, ctx):
            await on_compact(app, pilot)
            t = flat(app)
            self.assertIn("Which model?", t)
            self.assertIn("Update available: v3", t)
            self.assertIn("Press u to update", t)
            self.assertIn("keeps working", t)
            self.assertNotIn("v3 may run slower on this PC", t)                         # the AMD line only when the catalog row carries it
        self.run_app(case, ctx=ctx)

    def test_the_amd_line_is_added_when_the_row_carries_it(self):
        ctx, row = self.ctx_with_update()
        row.update_hint = "v3 may run slower on this PC."

        async def case(app, pilot, ctx):
            await on_compact(app, pilot)
            self.assertIn("v3 may run slower on this PC.", flat(app))
            await press(pilot, "u")
            self.assertIn("v3 may run slower on this PC.", flat(app))
        self.run_app(case, ctx=ctx)

    def test_no_offer_for_a_model_that_is_up_to_date(self):
        ctx, row = self.ctx_with_update(update=False)

        async def case(app, pilot, ctx):
            await on_compact(app, pilot)
            self.assertNotIn("Update available: v3", flat(app))
            await press(pilot, "u")
            self.assertIn("no update for this model", flat(app).lower())
        self.run_app(case, ctx=ctx)

    def test_u_asks_first_then_runs_the_update_and_reads_the_list_again(self):
        ctx, row = self.ctx_with_update()
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        cfg = Path(td.name) / "strata-qwen4-35b-a3b-compact.json"
        cfg.write_text("{}", encoding="utf-8")
        calls = []

        def run_update(path, on_event=None, proc_holder=None):
            calls.append(Path(path))
            on_event({"event": "progress", "step": "x", "done": 5 * 10 ** 9, "total": 15 * 10 ** 9})
            time.sleep(0.2)
            return {"updated": True, "needed": True, "failed": False, "note": ""}
        ctx.catalog.installed_config = lambda tag: cfg

        async def case(app, pilot, ctx):
            await on_compact(app, pilot)
            await press(pilot, "u")
            t = flat(app)
            self.assertIn("Update", t)
            self.assertIn("v3 file", t)
            self.assertIn("deleted last", t)
            self.assertEqual(calls, [], "nothing runs before the answer")
            await press(pilot, "enter")                                    # "Update now" is the first choice
            await pilot.pause(0.8)
            self.assertEqual(calls, [cfg])
            self.assertIn("is now the v3 file", flat(app))
        with mock.patch.object(tier_update_cmd, "run_update", run_update), mock.patch.object(ctx.catalog, "rows", return_value=ctx.rows):
            self.run_app(case, ctx=ctx)

    def test_later_runs_nothing_and_a_failed_update_says_why_and_keeps_v2(self):
        ctx, row = self.ctx_with_update()
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        cfg = Path(td.name) / "strata-qwen4-35b-a3b-compact.json"
        cfg.write_text("{}", encoding="utf-8")
        ctx.catalog.installed_config = lambda tag: cfg
        calls = []

        def run_update(path, on_event=None, proc_holder=None):
            calls.append(path)
            return {"updated": False, "note": "Not enough free disk space for the update: it needs about 18.3 GB and 4.0 GB are free. Nothing was changed."}

        async def case(app, pilot, ctx):
            await on_compact(app, pilot)
            await press(pilot, "u")
            await press(pilot, "down", "enter")                            # "Later"
            self.assertEqual(calls, [])
            await press(pilot, "u")
            await press(pilot, "enter")
            await pilot.pause(0.6)
            self.assertEqual(len(calls), 1)
            t = flat(app)
            self.assertIn("Not enough free disk space", t)
            self.assertIn("nothing was changed", t.lower())
        with mock.patch.object(tier_update_cmd, "run_update", run_update):
            self.run_app(case, ctx=ctx)


if __name__ == "__main__":
    unittest.main()
