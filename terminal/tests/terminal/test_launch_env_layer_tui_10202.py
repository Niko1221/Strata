"""#10202, release review: what the Advanced screen saves (an edited value, Del on an unknown flag = 'off') and what flags saved live in the preset's table, and the
environment layer (the Docker image's STRATA_SET, `--env-set`) never touches the table: nothing a person saved is lost, and the layer's own names come and go with STRATA_SET."""
from __future__ import annotations

from unittest import mock

from strata_cli.launch import store
from strata_cli.launch.app import Ctx
from strata_cli.launch.catalog import Catalog
from strata_cli.launch.runner import Result, Runner
from tests.terminal import test_launch_tui as tl
from tests.terminal.launch_support import HW_12, run_cli

HELP = "  --prefill N          prompt chunk size (default 2048)\n  --pool-cores LIST    pin workers\n  --draft on|off       Inkling drafter\n"
FAKE = Result(profile="launch-docker", urls=["http://127.0.0.1:8080"], key=None, tune_word=None, notices=[], config="/x")


class AdvancedScreenAndTheEnvironmentLayer(tl.Base):
    def ctx_with_engine(self):
        ctx = tl.make_ctx()
        ctx.settings.family, ctx.settings.model = "qwen", "IQ3_XXS"
        base = {"exe": "component:strata-engine", "args": ["--max-context", "32768", "--kv", "int8", "--prefill", "auto"]}
        for p in (mock.patch.object(Ctx, "base_config", lambda self: base), mock.patch.object(Ctx, "engine_exe", lambda self: "/engine/strata"),
                  mock.patch("strata_cli.launch.params.engine_help_text", return_value=HELP)):
            p.start()
            self.addCleanup(p.stop)
        return ctx

    def test_nothing_the_screens_or_flags_saved_is_touched_by_the_environment_layer(self):
        ctx = self.ctx_with_engine()
        seen = {}

        async def case(app, pilot, ctx):
            await tl.press(pilot, *("enter",) * 7)
            ctx.settings.extra["--pool-cores"] = "2,4"                       # what an earlier flag-made launch left in the table
            ctx.settings.extra["--draft"] = "off"
            app.screen.set_value("--prefill", "65536")                       # an edited row of the Advanced table (also over a flag-made one: nothing is lost either way)
            app.screen.set_value("--pool-cores", "6,8")
            app.screen.set_value("--newflag", "1")                           # "+ Add a setting by name"
            seen["settings"] = ctx.settings.copy()
        self.run_app(case, ctx=ctx)
        store.save(seen["settings"], "docker")
        table = dict(store.load("docker").extra)
        self.assertEqual(table, {"--pool-cores": "6,8", "--draft": "off", "--prefill": "65536", "--newflag": "1"})
        with mock.patch.object(Runner, "run", autospec=True, return_value=FAKE), mock.patch.object(Catalog, "hardware", lambda self, fresh=False: dict(HW_12, disk_free_gb=500.0)):
            for env in ("drafting=DFlash2", "spec=2", "", "prefill=8192"):
                code, out, err = run_cli(["launch", "--no-tui", "--preset", "docker", "--save-preset", "docker", "--env-set", env])
                self.assertEqual(code, 0, err or out)
                self.assertEqual(store.load("docker").extra, table, f"after --env-set {env!r}")
            self.assertEqual(store.load("docker").env_extra, {"--prefill": "8192"})

    def test_del_on_an_unknown_flag_saves_off_in_the_table_and_the_layer_does_not_bring_the_flag_back(self):
        ctx = self.ctx_with_engine()
        seen = {}

        async def case(app, pilot, ctx):
            await tl.press(pilot, *("enter",) * 7)
            ctx.settings.extra["--drafting"] = "DFlash2"
            app.screen.set_value("--drafting", "off")                         # what Del does on a flag the engine does not know (#6519): the table says off
            seen["settings"] = ctx.settings.copy()
        self.run_app(case, ctx=ctx)
        store.save(seen["settings"], "docker")
        with mock.patch.object(Runner, "run", autospec=True, return_value=FAKE), mock.patch.object(Catalog, "hardware", lambda self, fresh=False: dict(HW_12, disk_free_gb=500.0)):
            code, out, err = run_cli(["launch", "--no-tui", "--preset", "docker", "--save-preset", "docker", "--env-set", "spec=2"])
        self.assertEqual(code, 0, err or out)
        self.assertEqual(store.load("docker").extra, {"--drafting": "off"}, "off stays off: the engine is never handed --drafting")
