"""0.2.25 (PLAN-0224 items 26-29): the engine of a model shape (Inkling-2-Mini's strata-inkling, here the test shape q4_lite) in the update's reports.

Found by the 0.1.71 client checks (LIVE-TEST-0171, REL-0171) on an Inkling-only PC:
  * 26  `strata update --check` never listed the shape engine (only `strata update` brought it up to date);
  * 27  the Monitor's `u` offered "to update the engine 0.1.69" and installed the Strata (Qwen) engine the person never had;
  * 28  the start screen and the monitor knew a newer Strata engine only: no notice for an Inkling engine;
  * 29  after `u` while the model was serving: "strata-inkling is now 0.1.71", though the running server keeps the old engine until it is restarted.
"""
from __future__ import annotations

import io
import shutil
import sys
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from strata_cli import update_cmd  # noqa: E402
from strata_control import engine_component as ec, engine_update, shape_engine, signing, updater  # noqa: E402
from tests.terminal import update_fixture as fx  # noqa: E402
from tests.terminal.test_shape_engine import SHAPE, Base, model_entry, tree as tree_of  # noqa: E402


class Case(Base):
    def installed(self, *versions):
        for i, v in enumerate(versions):
            self.publish(*versions[: i + 1], sequence=i + 1)
            with mock.patch.object(shape_engine, "_test_start", return_value=(True, "x")):
                self.assertIsNotNone(self.ensure(), v)

    def ctx(self, **kw):
        return updater.Context(components=self.comp, source=self.url, trusted=signing.load_trusted_keys(), hardware=self.hw, **kw)

    def with_old_engine_and_newer_in_feed(self, title_model=True):
        self.installed("0.1.59")
        self.publish("0.1.59", "0.1.60", sequence=5, models=[model_entry()] if title_model else None)

    def only_a_shape_engine_here(self):
        shutil.rmtree(self.comp / "engine")                       # an Inkling-only PC: the Strata engine was never installed


class Check(Case):
    def test_check_lists_the_installed_shape_engine_and_the_newer_one(self):
        self.with_old_engine_and_newer_in_feed()
        report = updater.check(self.ctx())
        rows = report["shape_engines"]
        self.assertEqual(len(rows), 1, rows)
        row = rows[0]
        self.assertEqual((row["shape"], row["installed"], row["offered"], row["status"]), (SHAPE, "0.1.59", "0.1.60", "available"))
        self.assertEqual(row["title"], "Qwen4 Lite Test")
        self.assertGreater(row["download_bytes"], 0)

    def test_the_printed_check_says_it_in_a_line_and_points_to_the_update(self):
        self.with_old_engine_and_newer_in_feed()
        report = updater.check(self.ctx())
        out = io.StringIO()
        with redirect_stdout(out):
            update_cmd._print_check(report)
        text = out.getvalue()
        self.assertIn("Qwen4 Lite Test", text)
        self.assertIn("0.1.59 -> 0.1.60", text)
        self.assertIn("To update: strata update", text)

    def test_a_current_shape_engine_is_listed_as_up_to_date_and_no_update_is_pointed_to(self):
        self.installed("0.1.60")
        self.publish("0.1.60", sequence=5)
        report = updater.check(self.ctx())
        self.assertEqual(report["shape_engines"][0]["status"], "current")
        out = io.StringIO()
        with redirect_stdout(out):
            update_cmd._print_check(report)
        self.assertIn("0.1.60 is up to date", out.getvalue())

    def test_a_pc_without_a_shape_engine_has_an_empty_list(self):
        self.publish("0.1.60", sequence=5)
        self.assertEqual(updater.check(self.ctx())["shape_engines"], [])


class InklingOnly(Case):
    def test_check_does_not_offer_to_install_the_strata_engine(self):
        self.with_old_engine_and_newer_in_feed()
        self.only_a_shape_engine_here()
        report = updater.check(self.ctx())
        self.assertEqual(report["engine"]["status"], "not-used", report["engine"])
        self.assertEqual(report["shape_engines"][0]["status"], "available")
        out = io.StringIO()
        with redirect_stdout(out):
            update_cmd._print_check(report)
        self.assertNotIn("no engine installed yet", out.getvalue())

    def test_the_update_brings_the_shape_engine_up_and_installs_no_strata_engine(self):
        self.with_old_engine_and_newer_in_feed()
        self.only_a_shape_engine_here()
        with mock.patch.object(shape_engine, "_test_start", return_value=(True, "x")):
            out = updater.run_update(self.ctx(), control=False)
        components = [r.get("component") for r in out["results"]]
        self.assertNotIn("engine", components, out["results"])
        self.assertIn(shape_engine.component_id(SHAPE), components)
        self.assertEqual(shape_engine.newest_version(SHAPE, self.comp), "0.1.60")
        self.assertFalse((self.comp / "engine").exists() and any((self.comp / "engine").iterdir()), "the Strata engine must not be installed")

    def test_a_qwen_launch_that_wants_the_engine_gets_it_on_an_inkling_only_pc(self):
        """rc1 fix #8 (found by REL-0225 on the 5090): `strata launch` of a Qwen model runs `strata update --no-control --want-engine`; without the flag
        the update left the Strata engine out and the launch said there was no engine for the graphics card."""
        self.with_old_engine_and_newer_in_feed()
        self.only_a_shape_engine_here()
        ctx = self.ctx()
        self.assertFalse(updater.qwen_engine_wanted(ctx))
        self.assertTrue(updater.qwen_engine_wanted(ctx, want_engine=True))
        feed = updater.open_feed(ctx, updater.State(self.comp))
        self.assertEqual(updater.decide_engine(feed, ctx, updater.State(self.comp))["status"], "not-used")
        self.assertNotEqual(updater.decide_engine(feed, ctx, updater.State(self.comp), want_engine=True)["status"], "not-used")
        with mock.patch.object(updater, "update_engine", return_value={"component": "engine", "status": "updated", "changed": True}) as engine_step, \
                mock.patch.object(shape_engine, "_test_start", return_value=(True, "x")):
            out = updater.run_update(ctx, control=False, want_engine=True)
        self.assertEqual(engine_step.call_count, 1)
        self.assertIn("engine", [r.get("component") for r in out["results"]], out["results"])

    def test_a_plain_update_and_a_plain_check_still_leave_the_engine_out(self):
        self.with_old_engine_and_newer_in_feed()
        self.only_a_shape_engine_here()
        with mock.patch.object(updater, "update_engine", return_value={"component": "engine", "status": "updated", "changed": True}) as engine_step, \
                mock.patch.object(shape_engine, "_test_start", return_value=(True, "x")):
            out = updater.run_update(self.ctx(), control=False)
        self.assertEqual(engine_step.call_count, 0)
        self.assertNotIn("engine", [r.get("component") for r in out["results"]], out["results"])
        self.assertEqual(updater.check(self.ctx())["engine"]["status"], "not-used")
        self.assertNotEqual(updater.check(self.ctx(), want_engine=True)["engine"]["status"], "not-used")

    def test_the_update_command_accepts_the_flag(self):
        import argparse
        top = argparse.ArgumentParser()
        sp = top.add_subparsers(dest="command")
        comp = sp.add_parser("components").add_subparsers(dest="components_command")
        update_cmd.add_parsers(sp, comp)
        self.assertTrue(top.parse_args(["update", "--no-control", "--want-engine"]).want_engine)
        self.assertFalse(top.parse_args(["update", "--no-control"]).want_engine)
        self.assertTrue(top.parse_args(["components", "update", "--want-engine"]).want_engine)

    def test_the_consent_question_is_not_asked_for_an_engine_that_would_not_be_installed(self):
        self.with_old_engine_and_newer_in_feed()
        self.only_a_shape_engine_here()
        feed = updater.open_feed(self.ctx(), updater.State(self.comp))
        self.assertEqual(updater.pending_changes(feed, self.ctx(), updater.State(self.comp), control=False), [])

    def test_a_pc_with_nothing_installed_still_gets_the_strata_engine_from_an_update(self):
        shutil.rmtree(self.comp / "engine")
        self.publish("0.1.60", sequence=5)
        feed = updater.open_feed(self.ctx(), updater.State(self.comp))
        self.assertTrue(updater.qwen_engine_wanted(self.ctx()))
        self.assertNotEqual(updater.decide_engine(feed, self.ctx(), updater.State(self.comp))["status"], "not-used")


class Notice(Case):
    def test_the_cached_check_offers_the_shape_engine_to_the_start_screen_and_the_monitor(self):
        self.with_old_engine_and_newer_in_feed()
        self.only_a_shape_engine_here()
        updater.check(self.ctx())
        offers = ec.cached_offers(self.comp)
        self.assertEqual(offers["shapes"][SHAPE]["version"], "0.1.60")
        self.assertGreater(offers["shapes"][SHAPE]["bytes"], 0, "the size is kept for the Save screen's Download line")
        found = engine_update.notice(self.comp)
        self.assertIsNotNone(found)
        self.assertIn("0.1.60", found["line"])
        self.assertIn("Qwen4 Lite Test", found["line"])
        note = engine_update.monitor_note(self.comp)
        self.assertIn("0.1.60", note)
        self.assertIn("Press u to update", note)
        self.assertNotIn("strata-engine", note)
        self.assertIn("update available", ec.cached_notice(self.comp))

    def test_the_app_sees_a_newer_shape_engine_as_its_engine_offer_and_the_terminal_notice_is_unchanged(self):
        # 0.2.28: Control moved on, q4-lite stayed; the app reads only update_available.engine (its card, its forced engine step), so the shape's offer was invisible to it
        self.with_old_engine_and_newer_in_feed()
        updater.check(self.ctx())
        plain = ec.cached_offers(self.comp)
        self.assertIsNone(plain["engine"], "the Terminal's own reading is untouched")
        app = ec.app_offers(self.comp)
        self.assertEqual(app["engine"], "0.1.60")
        self.assertEqual(app["shapes"][SHAPE]["version"], "0.1.60", "the shapes row stays")
        self.assertEqual(ec.status(self.comp)["update_available"]["engine"], "0.1.60", "`strata components engine`, which the app's host reads")
        self.assertEqual(engine_update.notice(self.comp)["line"].count("0.1.60"), 1, "the start screen and the monitor do not name it twice")

    def test_a_strata_engine_offer_of_its_own_is_not_replaced_by_the_shape_version(self):
        self.with_old_engine_and_newer_in_feed()
        updater.check(self.ctx())
        with mock.patch.object(ec, "cached_offers", return_value={"engine": "0.1.70", "app": None, "shapes": {SHAPE: {"version": "0.1.60", "title": "t", "installed": "0.1.59", "bytes": 1}}}):
            self.assertEqual(ec.app_offers(self.comp)["engine"], "0.1.70")
        with mock.patch.object(ec, "cached_offers", return_value={"engine": None, "app": None, "shapes": {}}):
            self.assertIsNone(ec.app_offers(self.comp)["engine"])

    def test_the_app_offer_goes_away_with_the_shape_update(self):
        self.with_old_engine_and_newer_in_feed()
        updater.check(self.ctx())
        self.assertEqual(ec.app_offers(self.comp)["engine"], "0.1.60")
        with mock.patch.object(shape_engine, "_test_start", return_value=(True, "x")):
            updater.run_update(self.ctx(), control=False)
        self.assertIsNone(ec.app_offers(self.comp)["engine"])

    def test_the_notice_goes_away_when_the_engine_is_current(self):
        self.with_old_engine_and_newer_in_feed()
        updater.check(self.ctx())
        self.assertIsNotNone(engine_update.notice(self.comp))
        with mock.patch.object(shape_engine, "_test_start", return_value=(True, "x")):
            updater.run_update(self.ctx(), control=False)
        self.assertIsNone(engine_update.notice(self.comp))
        self.assertEqual(ec.cached_offers(self.comp).get("shapes") or {}, {})

    def test_a_shape_engine_installed_after_the_check_that_is_not_older_drops_the_offer(self):
        self.with_old_engine_and_newer_in_feed()
        updater.check(self.ctx())
        self.publish("0.1.59", "0.1.60", sequence=6)
        with mock.patch.object(shape_engine, "_test_start", return_value=(True, "x")):
            self.assertIsNotNone(self.ensure())
        self.assertEqual(ec.cached_offers(self.comp).get("shapes") or {}, {})


class Bar(Case):
    def test_the_download_of_a_shape_engine_reports_its_percent_to_a_screen_with_a_bar(self):
        self.publish("0.1.59")
        calls = []
        with mock.patch.object(shape_engine, "_test_start", return_value=(True, "x")):
            exe = self.ensure(progress=calls.append)
        self.assertIsNotNone(exe)
        self.assertTrue(calls, "the bar was told nothing: it stays at 0% for the whole download (LIVE-TEST-0171)")
        self.assertEqual(calls[-1], 100)
        self.assertEqual(calls, sorted(calls))

    def test_without_a_progress_callback_nothing_changes(self):
        self.publish("0.1.59")
        with mock.patch.object(shape_engine, "_test_start", return_value=(True, "x")):
            self.assertIsNotNone(self.ensure())


class InstallFile(Case):
    """PLAN-0224 item 30 (LIVE-TEST-0171): `strata components install-file` refused the engine of a model shape ("engine-component.json is not an engine component (id 'strata-inkling')"),
    so an Inkling engine could not be put in place from a file (the offline path)."""

    def archive(self, version="0.1.59", key=None):
        self.publish(version, sequence=3, key=key)
        found = sorted((self.release / "shapes").glob("*.tar.gz")) + sorted((self.release / "shapes").glob("*.zip"))
        self.assertTrue(found, list((self.release / "shapes").iterdir()))
        return found[-1]

    def test_the_file_is_installed_beside_the_strata_engine_and_started_once(self):
        archive = self.archive()
        shutil.rmtree(self.comp / "shapes", ignore_errors=True)
        with mock.patch.object(shape_engine, "_test_start", return_value=(True, "x")) as started:
            out = updater.install_engine_file(self.ctx(), archive)
        self.assertTrue(started.called)
        self.assertEqual((out["status"], out["changed"], out["shape"], out["installed_after"]), ("installed", True, SHAPE, "0.1.59"), out)
        self.assertEqual(shape_engine.newest_version(SHAPE, self.comp), "0.1.59")
        self.assertEqual(self.strata_before, tree_of(self.comp / "engine"), "the Strata engine's files must not change")
        self.assertTrue(archive.is_file(), "the file the person chose stays where it is")
        self.assertIn("0.1.59", out["note"])

    def test_a_second_install_of_the_same_file_changes_nothing(self):
        archive = self.archive()
        with mock.patch.object(shape_engine, "_test_start", return_value=(True, "x")):
            updater.install_engine_file(self.ctx(), archive)
            again = updater.install_engine_file(self.ctx(), archive)
        self.assertEqual((again["status"], again["changed"]), ("current", False))

    def test_a_newer_file_goes_next_to_the_older_engine(self):
        old = self.archive("0.1.59")
        with mock.patch.object(shape_engine, "_test_start", return_value=(True, "x")):
            updater.install_engine_file(self.ctx(), old)
            new = self.archive("0.1.60")
            out = updater.install_engine_file(self.ctx(), new)
        self.assertEqual((out["status"], out["installed_before"], out["installed_after"]), ("updated", "0.1.59", "0.1.60"))
        self.assertEqual(self.folders(), ["0.1.59", "0.1.60"])

    def test_a_file_signed_by_another_key_is_refused_and_nothing_is_installed(self):
        other = fx.make_key()
        archive = self.archive(key=other)
        shutil.rmtree(self.comp / "shapes", ignore_errors=True)
        with mock.patch.object(shape_engine, "_test_start", return_value=(True, "x")):
            with self.assertRaises(updater.UpdateError) as raised:
                updater.install_engine_file(self.ctx(), archive)
        self.assertEqual(raised.exception.exit_code, 5)
        self.assertEqual(shape_engine.installed_shapes(self.comp), [])

    def test_an_engine_that_does_not_start_is_removed(self):
        archive = self.archive()
        shutil.rmtree(self.comp / "shapes", ignore_errors=True)
        with mock.patch.object(shape_engine, "_test_start", return_value=(False, "it did not answer")):
            with self.assertRaises(updater.UpdateError):
                updater.install_engine_file(self.ctx(), archive)
        self.assertEqual(shape_engine.installed_shapes(self.comp), [])

    def test_the_command_says_it_in_a_line(self):
        archive = self.archive()
        import io
        from contextlib import redirect_stdout
        from strata_cli.cli import main
        out = io.StringIO()
        with mock.patch.object(shape_engine, "_test_start", return_value=(True, "x")), mock.patch.object(updater, "detect_hardware", return_value=dict(self.hw)), \
                mock.patch.object(updater, "serving_now", return_value=[]), redirect_stdout(out):
            code = main(["components", "install-file", str(archive), "--components-dir", str(self.comp)])
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn("0.1.59", out.getvalue())


class AfterTheUpdate(Case):
    def test_a_model_that_keeps_serving_is_told_to_restart(self):
        self.with_old_engine_and_newer_in_feed()
        serving = [{"profile": "launch-inkling", "state": "ready"}]
        with mock.patch.object(shape_engine, "_test_start", return_value=(True, "x")):
            out = updater.run_update(self.ctx(serving=lambda: serving), control=False)
        row = [r for r in out["results"] if r.get("shape") == SHAPE][0]
        self.assertEqual(row["status"], "updated")
        self.assertTrue(row.get("restart_needed"))
        text = engine_update.summary(out)
        self.assertIn("0.1.60", text)
        self.assertIn("Qwen4 Lite Test", text)
        self.assertIn("Restart the model to use it", text)
        self.assertNotIn("strata-q4-lite", text)

    def test_nothing_serving_no_restart_words(self):
        self.with_old_engine_and_newer_in_feed()
        with mock.patch.object(shape_engine, "_test_start", return_value=(True, "x")):
            out = updater.run_update(self.ctx(serving=lambda: []), control=False)
        text = engine_update.summary(out)
        self.assertIn("0.1.60", text)
        self.assertNotIn("Restart the model", text)
