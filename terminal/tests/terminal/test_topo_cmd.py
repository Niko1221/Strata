"""`strata topo [--json]` (strata_cli/topo_cmd.py): runs the engine's strata-topo and prints its report.  The program itself is faked here (its run is the one
seam, `run_probe`); the real program is tested on a GPU box by engine/tests/mgpu.  Checks the words, the exit codes, the JSON envelope, the argument
pass-through and that a missing program is a sentence, not a traceback."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_cli import topo_cmd
from tests.terminal.launch_support import Home, run_cli

TOPO = {
    "schema_version": 1, "backend": "cuda", "driver": "CUDA runtime 12.6, driver 12.9", "host": "", "primary": 0, "warnings": [],
    "devices": [{"index": 0, "ordinal": 0, "name": "RTX A4000", "sms": 48, "vram_total": 17179869184},
                {"index": 1, "ordinal": 1, "name": "RTX A4000", "sms": 48, "vram_total": 17179869184}],
    "links": [{"from": 0, "to": 1, "path": "host_staged", "gbps_staged": 11.7, "lat_staged_us": 28.0},
              {"from": 1, "to": 0, "path": "host_staged", "gbps_staged": 11.9, "lat_staged_us": 27.0}],
}


class Topo(unittest.TestCase):
    def setUp(self):
        self.home = Home().__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)
        fd, name = tempfile.mkstemp(prefix="strata-topo-fake-")
        os.close(fd)
        self.exe = name
        self.addCleanup(os.unlink, name)

    def probe(self, code=0, out=None, err="", argv=("topo", "--json")):
        calls = []

        def fake(exe, args, timeout):
            calls.append((str(exe), list(args), timeout))
            return code, (json.dumps(TOPO) if out is None else out), err

        with mock.patch.object(topo_cmd, "run_probe", fake):
            res = run_cli([*argv, "--exe", self.exe])
        return res, calls

    def test_json_is_the_engines_topology_plus_ok(self):
        (code, out, err), calls = self.probe()
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertIs(data["ok"], True)
        self.assertEqual(data["schema_version"], 1)
        self.assertEqual([d["name"] for d in data["devices"]], ["RTX A4000", "RTX A4000"])
        self.assertEqual(data["links"][0]["path"], "host_staged")
        self.assertEqual(calls[0][0], self.exe)
        self.assertEqual(calls[0][1], ["--json"])

    def test_output_json_is_the_same_as_dash_dash_json(self):
        (code, out, _), calls = self.probe(argv=("topo", "--output", "json"))
        self.assertEqual(code, 0)
        self.assertIs(json.loads(out)["ok"], True)
        self.assertEqual(calls[0][1], ["--json"])

    def test_human_prints_the_engines_table_and_asks_for_no_json(self):
        (code, out, _), calls = self.probe(out="backend cuda, 2 device(s)\n  [0] ordinal 0  RTX A4000\n", argv=("topo",))
        self.assertEqual(code, 0)
        self.assertIn("RTX A4000", out)
        self.assertEqual(calls[0][1], [])

    def test_the_options_reach_the_program(self):
        (code, _, _), calls = self.probe(argv=("topo", "--json", "--no-measure", "--no-p2p", "--devices", "0,1", "--timeout", "30"))
        self.assertEqual(code, 0)
        self.assertEqual(calls[0][1], ["--json", "--no-measure", "--no-p2p", "--devices", "0,1"])
        self.assertEqual(calls[0][2], 30.0)

    def test_a_machine_without_a_gpu_is_a_valid_empty_answer(self):
        empty = dict(TOPO, devices=[], links=[], warnings=["the runtime enumerates no GPU"])
        (code, out, err), _ = self.probe(code=3, out=json.dumps(empty), err="strata-topo: warning: the runtime enumerates no GPU\n")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["devices"], [])
        self.assertIn("no GPU", err)

    def test_the_program_failing_is_one_sentence_and_exit_5(self):
        (code, out, _), _ = self.probe(code=1, out="", err="CUDA error: unknown\nstrata-topo: boom\n")
        self.assertEqual(code, 5)
        e = json.loads(out)
        self.assertIs(e["ok"], False)
        self.assertEqual(e["error"]["code"], "topo_failed")
        self.assertIn("boom", e["error"]["message"])
        (code, out, err), _ = self.probe(code=1, out="", err="boom\n", argv=("topo",))
        self.assertEqual(code, 5)
        self.assertIn("boom", err)
        self.assertEqual(out, "")

    def test_output_that_is_not_a_topology_is_refused(self):
        for bad in ("not json", "[]", json.dumps({"schema_version": 2, "devices": []}), json.dumps({"schema_version": 1})):
            (code, out, _), _ = self.probe(out=bad)
            self.assertEqual(code, 5, bad)
            self.assertEqual(json.loads(out)["error"]["code"], "topo_bad_output", bad)

    def test_a_timeout_stops_the_probe(self):
        with mock.patch.object(topo_cmd, "run_probe", side_effect=subprocess.TimeoutExpired("x", 1)):
            code, out, _ = run_cli(["topo", "--json", "--exe", self.exe])
        self.assertEqual(code, 5)
        self.assertEqual(json.loads(out)["error"]["code"], "topo_timeout")

    def test_a_program_that_cannot_start_is_said(self):
        with mock.patch.object(topo_cmd, "run_probe", side_effect=PermissionError(13, "Permission denied")):
            code, out, _ = run_cli(["topo", "--json", "--exe", self.exe])
        self.assertEqual(code, 5)
        self.assertEqual(json.loads(out)["error"]["code"], "topo_failed")

    def test_a_missing_program_is_a_sentence_not_a_traceback(self):
        missing = str(Path(self.exe).with_name("no-such-strata-topo"))
        code, out, err = run_cli(["topo", "--json", "--exe", missing])
        self.assertEqual(code, 5)
        e = json.loads(out)
        self.assertEqual(e["error"]["code"], "topo_unavailable")
        self.assertIn("strata-topo", e["error"]["message"])
        self.assertNotIn("Traceback", out + err)
        code, out, err = run_cli(["topo", "--exe", missing])
        self.assertEqual(code, 5)
        self.assertIn("strata-topo", err)
        self.assertEqual(out, "")

    def test_where_it_looks(self):
        self.assertEqual(topo_cmd.candidates("/x/y"), [Path("/x/y")])
        with mock.patch.dict(os.environ, {"STRATA_TOPO_EXE": "/e/strata-topo"}):
            self.assertEqual(topo_cmd.candidates()[0], Path("/e/strata-topo"))
        names = [str(p) for p in topo_cmd.candidates()]
        self.assertTrue(any(n.replace("\\", "/").endswith("engine/" + topo_cmd.EXE_NAME) for n in names), names)
        self.assertIsNone(topo_cmd.find_exe(str(Path(self.exe).with_name("nope"))))
        self.assertEqual(topo_cmd.find_exe(self.exe), Path(self.exe))

    def test_the_child_gets_the_quiet_crash_environment(self):
        seen = {}

        def fake_run(cmd, **kw):
            seen.update(kw)
            return subprocess.CompletedProcess(cmd, 0, "{}", "")

        with mock.patch.object(subprocess, "run", fake_run):
            topo_cmd.run_probe(Path(self.exe), ["--json"], 5.0)
        self.assertEqual(seen["env"]["GGML_NO_BACKTRACE"], "1")
        self.assertEqual(seen["timeout"], 5.0)

    def test_help_lists_the_command_and_nothing_else_changed(self):
        code, out, _ = run_cli(["topo", "--help"])
        self.assertEqual(code, 0)
        for word in ("--json", "--exe", "--no-measure", "--no-p2p", "--devices"):
            self.assertIn(word, out)
        code, out, _ = run_cli(["--help"])
        self.assertEqual(code, 0)
        self.assertIn("topo", out)
        self.assertIn("split-engine", out)
        self.assertIn("launch", out)


if __name__ == "__main__":
    unittest.main()
