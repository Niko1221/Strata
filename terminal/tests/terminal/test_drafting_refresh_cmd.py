"""`strata drafting refresh --config FILE [--check]` (strata_cli/drafting_cmd.py): the app's way to bring an installed model's draft layer to Qwen's new weights.  setup.py does the work; this command
checks, runs it, and passes its lines on as the app's progress events."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from strata_cli import drafting_cmd
from strata_control import drafter_source as DS
from strata_control import prepared_files, qwen4_family as F

UD = "UD-Q4_K_XL"


def old_install(folder: Path) -> Path:
    rt = folder / "mtp-rt"
    rt.mkdir(parents=True)
    (rt / "dense.bin").write_bytes(b"OLD")
    prepared_files.stamp(rt, "mtp_rt")
    cfg = folder / "strata-x.json"
    cfg.write_text(json.dumps({"model_name": F.model_key(UD), "args": [], F.MTP_CONFIG_KEY: str(rt)}), encoding="utf-8")
    return cfg


def run(args: dict) -> tuple[int, list]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = drafting_cmd._refresh(SimpleNamespace(**{"drafting_command": "refresh", "output": "jsonl", "check": False, **args}))
    return code, [json.loads(x) for x in out.getvalue().splitlines() if x.strip()]


class FakePopen:
    """setup.py --refresh-draft-layer: prints `lines`; `then` runs when it ends (a successful refresh stamps the runtime)."""
    def __init__(self, lines, then=None):
        self.lines, self.then, self.argv = lines, then, None

    def __call__(self, argv, **kw):
        self.argv, self.kw = argv, kw
        self.stdout = iter([x + "\n" for x in self.lines])
        return self

    def wait(self):
        if self.then:
            self.then()
        return 0


class Check(unittest.TestCase):
    def test_check_says_whether_a_refresh_is_due_and_changes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = old_install(Path(d))
            code, events = run({"config": str(cfg), "check": True})
            self.assertEqual((code, events), (0, [{"schema_version": 1, "ok": True, "refresh": True}]))
            DS.stamp(Path(d) / "mtp-rt", DS.expected(UD))
            self.assertEqual(run({"config": str(cfg), "check": True})[1], [{"schema_version": 1, "ok": True, "refresh": False}])
            self.assertEqual((Path(d) / "mtp-rt" / "dense.bin").read_bytes(), b"OLD")

    def test_a_failed_try_pauses_the_check_but_not_the_command(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = old_install(Path(d))
            DS.mark_failed(Path(d) / "mtp-rt", "no connection")
            self.assertFalse(run({"config": str(cfg), "check": True})[1][0]["refresh"])
            popen = FakePopen(["  nothing"], then=None)
            with mock.patch("subprocess.Popen", popen):
                run({"config": str(cfg)})
            self.assertIsNotNone(popen.argv, "an explicit run goes ahead")

    def test_drafting_off_and_a_bad_config(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = old_install(Path(d))
            data = json.loads(cfg.read_text())
            cfg.write_text(json.dumps({**data, "mtp": False}))
            self.assertFalse(run({"config": str(cfg), "check": True})[1][0]["refresh"])
            code, events = run({"config": str(Path(d) / "missing.json"), "check": True})
            self.assertEqual(code, 2)
            self.assertFalse(events[0]["ok"])


class RunIt(unittest.TestCase):
    def test_progress_lines_become_events_and_a_finished_refresh_says_so(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = old_install(Path(d))
            popen = FakePopen(["  Updating the draft layer to Qwen's new version (about 1.7 GB to fetch, one time) ...", "  MTP draft layer:   0.44 / 1.72 GB (25%)",
                               "  [ok] the draft layer is now Qwen's new version"], then=lambda: DS.stamp(Path(d) / "mtp-rt", DS.expected(UD)))
            with mock.patch("subprocess.Popen", popen):
                code, events = run({"config": str(cfg)})
            self.assertEqual(code, 0)
            self.assertEqual(popen.argv[1:], [str(Path(drafting_cmd.__file__).resolve().parents[1] / "setup.py"), "--refresh-draft-layer", str(cfg)])
            self.assertEqual(popen.kw["env"]["STRATA_CONTROL_INSTALL"], "1")
            progress = [e for e in events if e.get("event") == "progress"]
            self.assertEqual(progress, [{"schema_version": 1, "event": "progress", "step": drafting_cmd.REFRESH_STEP, "done": 440_000_000, "total": 1_720_000_000}])
            self.assertEqual(events[-1], {"schema_version": 1, "ok": True, "event": "result", "refreshed": True, "needed": True, "note": ""})

    def test_a_refresh_that_did_not_happen_is_a_result_not_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = old_install(Path(d))
            popen = FakePopen(["  [!] the new draft layer could not be made (no connection): the earlier one is used, and Strata tries again later"])
            with mock.patch("subprocess.Popen", popen):
                code, events = run({"config": str(cfg)})
            self.assertEqual(code, 0)
            self.assertTrue(events[-1]["ok"])
            self.assertIs(events[-1]["refreshed"], False)
            self.assertIn("could not be made (no connection)", events[-1]["note"])
            self.assertEqual((Path(d) / "mtp-rt" / "dense.bin").read_bytes(), b"OLD")

    def test_nothing_due_runs_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = old_install(Path(d))
            DS.stamp(Path(d) / "mtp-rt", DS.expected(UD))
            with mock.patch("subprocess.Popen", side_effect=AssertionError("nothing to run")):
                code, events = run({"config": str(cfg)})
            self.assertEqual((code, events[-1]["refreshed"], events[-1]["needed"]), (0, False, False))

    def test_the_setup_that_cannot_start_leaves_the_earlier_layer(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = old_install(Path(d))
            with mock.patch("subprocess.Popen", side_effect=OSError(2, "No such file")):
                code, events = run({"config": str(cfg)})
            self.assertEqual(code, 0)
            self.assertIs(events[-1]["refreshed"], False)
            self.assertIn("the earlier one is used", events[-1]["note"])

    def test_the_figures_of_both_download_lines(self):
        self.assertEqual(drafting_cmd._figures("  MTP draft layer:   0.44 / 1.72 GB (25%)"), (440_000_000, 1_720_000_000))
        self.assertEqual(drafting_cmd._figures("  Qwen4-35B-A3B-MTP.strata: 0.12 of 0.38 GB (30%)"), (120_000_000, 380_000_000))
        self.assertIsNone(drafting_cmd._figures("  making the draft layer's runtime ..."))


if __name__ == "__main__":
    unittest.main()
