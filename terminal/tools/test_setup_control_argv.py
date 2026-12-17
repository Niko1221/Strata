"""The desktop app's installer (setup.CONTROL) only runs its bundled tools: run() refuses any argv whose second word is not a tool under tools/.  0.2.26 user bug: the UD GGUF draft-layer build handed run()
`[python, "-I", "-B", tool, ...]`, run() refused ("the desktop app's installer only runs its bundled preparation tools ... -I"), and because that refusal was not in the drafter's except list the whole install stopped,
although the drafter is optional.  Every Qwen4 GGUF install in the app on a card of 6 GB or more (MTP Auto is on there) hit it.

    python -m pytest tools/test_setup_control_argv.py
"""
from __future__ import annotations

import ast
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402
from strata_control import acquisition, qwen4_family  # noqa: E402

PYTHON_FLAGS = {"-I", "-B", "-E", "-s", "-S", "-u", "-O", "-OO", "-X", "-W", "-b", "-d", "-q", "-R", "-v", "-x"}


def python_lists():
    """Every list literal in setup.py that starts with `sys.executable`: [(line, [elements as source])]."""
    src = (HERE.parent / "setup.py").read_text(encoding="utf-8")
    out = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.List) and node.elts and ast.unparse(node.elts[0]) == "sys.executable":
            out.append((node.lineno, node.elts))
    return out


class EveryArgvIsOneTheAppRuns(unittest.TestCase):
    def test_no_python_argv_starts_with_an_interpreter_flag(self):
        """run() in app mode wants argv[1] to be a tool under tools/: a leading -I / -B / -E / -s makes it refuse.  (-m is the pip path, which the app never takes: pip_install returns before it in app mode.)"""
        bad = [(line, [ast.unparse(e) for e in elts[:3]]) for line, elts in python_lists()
               if len(elts) > 1 and isinstance(elts[1], ast.Constant) and isinstance(elts[1].value, str) and elts[1].value in PYTHON_FLAGS]
        self.assertEqual(bad, [], "an argv that the desktop app's run() refuses")


class TheDrafterNeverStopsAnInstall(unittest.TestCase):
    def run_chain(self, *, control=True, side_effect=None):
        calls = []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "CONTROL", control), mock.patch.object(setup, "say"), mock.patch.object(setup, "warn") as warned, \
                mock.patch.object(setup, "qwen4_mtp_repos", lambda probe=True: ["https://huggingface.co/Qwen/x/"]), \
                mock.patch.object(setup.subprocess, "run", side_effect=side_effect or (lambda argv, **kw: (calls.append([str(a) for a in argv]), mock.Mock(returncode=0, stdout=""))[1])):
            rt = setup.qwen4_gguf_mtp_rt(Path(d))
            return rt, calls, [str(c.args[0]) for c in warned.call_args_list]

    def test_in_app_mode_the_three_steps_run_without_a_refusal(self):
        rt, calls, warnings = self.run_chain()
        self.assertEqual(len(calls), 3, calls)                                                  # fetch, pack, make: each one run() accepted
        for argv in calls[:2]:
            self.assertEqual(Path(argv[0]), Path(sys.executable))
            self.assertEqual(Path(argv[1]).resolve().parent, (setup.ROOT / "tools").resolve(), argv)       # a bundled tool, not a flag
        self.assertEqual(calls[2][0], str(setup.native_helpers.program("prepare")))                       # then this Strata's bin/strata-prepare
        self.assertEqual([Path(a[1]).name for a in calls], ["mtp_fetch.py", "mtp_pack.py", "mtp-rt"])
        self.assertIsNone(rt)                                                                    # nothing was written (the processes are mocked): MTP off, said once, the install goes on
        self.assertTrue(any("runtime was not written" in w for w in warnings), warnings)

    def test_a_refusal_is_mtp_off_not_a_stopped_install(self):
        def refuse(argv, **kw):
            raise acquisition.AcquisitionRefused("the desktop app's installer only runs its bundled preparation tools")
        with mock.patch.object(setup, "run", side_effect=refuse), mock.patch.object(setup, "qwen4_mtp_repos", lambda probe=True: ["https://huggingface.co/Qwen/x/"]):
            with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "say"), mock.patch.object(setup, "warn") as warned:
                rt = setup.qwen4_gguf_mtp_rt(Path(d))
        self.assertIsNone(rt)
        self.assertTrue(any("could not be prepared" in str(c.args[0]) and "MTP is off" in str(c.args[0]) for c in warned.call_args_list), warned.call_args_list)

    def test_the_guard_itself_stays_strict(self):
        with mock.patch.object(setup, "CONTROL", True), mock.patch.object(setup.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="")) as sp, mock.patch.object(setup, "say"):
            for cmd in ([sys.executable, "-I", "-B", str(setup.ROOT / "tools" / "mtp_fetch.py")], [sys.executable, "-m", "pip", "install", "x"], [sys.executable, "-c", "print(1)"],
                        ["/usr/bin/cmake", "--build", "."], [sys.executable, str(Path(sys.executable).parent / "evil.py")]):
                with self.assertRaises(acquisition.AcquisitionRefused, msg=cmd):
                    setup.run(cmd)
            sp.assert_not_called()
            with self.assertRaises(acquisition.AcquisitionRefused):
                setup.run([str(setup.native_helpers.program("fetch")), "hash", "x"])                # another of this Terminal's programs: not a preparation step
            sp.assert_not_called()
            setup.run([sys.executable, str(setup.ROOT / "tools" / "mtp_fetch.py"), "fetch"])      # a bundled tool: allowed
            sp.assert_called_once()
            setup.run([str(setup.native_helpers.program("prepare")), "qwen4-trunk"])              # bin/strata-prepare: allowed
            self.assertEqual(sp.call_count, 2)


class ThePreparationStepsRunInAppMode(unittest.TestCase):
    def test_qwen4_gguf_prepare_hands_run_accepted_argvs(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "m"
            folder.mkdir()
            shard1 = folder / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
            shard1.write_bytes(b"x")
            seen = []
            with mock.patch.object(setup, "CONTROL", True), mock.patch.object(setup, "say"), mock.patch.object(setup.subprocess, "run", side_effect=lambda argv, **kw: (seen.append([str(a) for a in argv]), mock.Mock(returncode=0, stdout=""))[1]):
                setup.qwen4_gguf_prepare(folder, shard1, Path(d) / "pack", qwen4_family.GGUF_BUILD)
            self.assertEqual([Path(a[1]).name for a in seen], ["qwen4-trunk", "iq-pack"])
            self.assertEqual(seen[0][0], str(setup.native_helpers.program("prepare")))


if __name__ == "__main__":
    unittest.main()
