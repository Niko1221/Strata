"""#10202, release review: a preset made on the Advanced screen counts as --set-origin, so --clear-set (the Docker entry point passes it at every start) drops
its stale names; what a flag saved in the same table stays; a name deleted on the screen is forgotten."""
from __future__ import annotations

import json
from unittest import mock

from strata_cli.launch import params, settings as S, store
from strata_cli.launch.app import Ctx
from strata_cli.launch.runner import Result, Runner
from strata_cli.launch.catalog import Catalog
from tests.terminal import test_launch_tui as tl
from tests.terminal.launch_support import HW_12, run_cli

HELP = "  --prefill N          prompt chunk size (default 2048)\n  --pool-cores LIST    pin workers\n  --draft on|off       Inkling drafter\n"
FAKE = Result(profile="launch-docker", urls=["http://127.0.0.1:8080"], key=None, tune_word=None, notices=[], config="/x")


class AdvancedScreenOrigins(tl.Base):
    def ctx_with_engine(self):
        ctx = tl.make_ctx()
        ctx.settings.family, ctx.settings.model = "qwen", "IQ3_XXS"
        base = {"exe": "component:strata-engine", "args": ["--max-context", "32768", "--kv", "int8", "--prefill", "auto"]}
        for p in (mock.patch.object(Ctx, "base_config", lambda self: base), mock.patch.object(Ctx, "engine_exe", lambda self: "/engine/strata"),
                  mock.patch("strata_cli.launch.params.engine_help_text", return_value=HELP)):
            p.start()
            self.addCleanup(p.stop)
        return ctx

    def test_a_preset_made_on_the_advanced_screen_is_cleared_of_its_set_names_only(self):
        ctx = self.ctx_with_engine()
        seen = {}

        async def case(app, pilot, ctx):
            await tl.press(pilot, *("enter",) * 7)
            screen = app.screen
            ctx.settings.put_extra("--pool-cores", "2,4", origin="flag")      # what a flag-made launch left in the table (the family step empties it, so it is put here)
            ctx.settings.put_extra("--draft", "off", origin="flag")
            screen.set_value("--drafting", "DFlash2")                      # "+ Add a setting by name": the wrong name of the report
            screen.set_value("--prefill", "65536")
            self.assertEqual(sorted(ctx.settings.set_keys), ["--drafting", "--prefill"], "Advanced values are --set values")
            names = [it.key for it in app.screen.menu().items]
            for _ in range(names.index("--prefill")):
                await tl.press(pilot, "down")
            await tl.press(pilot, "delete")                                  # Del: back to the tuned value
            self.assertEqual(sorted(ctx.settings.set_keys), ["--drafting"], "and a deleted name is forgotten")
            self.assertNotIn("--prefill", ctx.settings.extra)
            seen["settings"] = ctx.settings.copy()
        self.run_app(case, ctx=ctx)
        store.save(seen["settings"], "docker")
        saved = json.loads(store._path("docker").read_text(encoding="utf-8"))
        self.assertEqual(saved["set_keys"], ["--drafting"])
        self.assertEqual(saved["extra"], {"--draft": "off", "--drafting": "DFlash2", "--pool-cores": "2,4"})
        # the Docker start: the preset exists, STRATA_SET no longer names --drafting
        with mock.patch.object(Runner, "run", autospec=True, return_value=FAKE), mock.patch.object(Catalog, "hardware", lambda self, fresh=False: dict(HW_12, disk_free_gb=500.0)):
            code, out, err = run_cli(["launch", "--no-tui", "--preset", "docker", "--clear-set", "--save-preset", "docker", "--set", "prefill=8192"])
        self.assertEqual(code, 0, err or out)
        after = store.load("docker")
        self.assertEqual(after.extra, {"--draft": "off", "--pool-cores": "2,4", "--prefill": "8192"}, "the stale --drafting goes, the flag-made values stay")
        self.assertEqual(after.set_keys, ["--prefill"])

    def test_a_family_switch_that_empties_the_table_leaves_no_names_behind(self):
        ctx = self.ctx_with_engine()
        ctx.settings.put_extra("--drafting", "DFlash2", origin="set")
        ctx.settings.extra = {}                                              # screens.py: choosing Hy4-Flash or Inkling empties the table
        self.assertEqual(ctx.settings.to_dict()["set_keys"], [])
        ctx.settings.put_extra("--pool-cores", "2", origin="flag")
        self.assertEqual(ctx.settings.set_keys, [])
