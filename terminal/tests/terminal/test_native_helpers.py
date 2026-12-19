"""The contract with the Terminal's Rust programs (strata_control/native_helpers.py), with stand-in programs: required and found in one place
only, one versioned envelope, bounded, strict JSON, schema-checked. Anything that breaks the contract is an error, and so is a refusal the
program gives within it: there is no second implementation to fall back to. The real strata-gguf is checked against the files of
test_own_files.py, test_custom_models_0223.py and test_model_scan.py; the real strata-fetch hashes a file here (LongCommands)."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import fetch, gguf_preflight, native_helpers
from strata_control.profiles import ProfileError
from tests.terminal.test_own_files import gguf_bytes

VALID = {"architecture": "qwen4exp", "projector_type": None, "tokenizer_model": "gpt2", "tokenizer_tokens_present": True,
         "tokenizer_merges_present": True, "tensor_count_reported": 1, "tensor_count_scanned": 1, "tensor_types": {"IQ3_S": 1},
         "expert_tensor_types": {"IQ3_S": 1}, "header_bytes_scanned": 160, "payload_bytes_required": 98, "payload_extent_valid": True}


class Place(unittest.TestCase):
    def test_the_bin_folder_of_the_terminal_unless_the_variable_names_another(self):
        name = "strata-gguf.exe" if os.name == "nt" else "strata-gguf"
        terminal = Path(native_helpers.__file__).resolve().parents[1]
        self.assertEqual(native_helpers.program("gguf", environ={}), terminal / "bin" / name)
        self.assertEqual(native_helpers.program("gguf", environ={native_helpers.DIR_ENV: "/x/y"}), Path("/x/y") / name)


@unittest.skipIf(os.name == "nt", "script stand-ins for the program; the Windows program needs a real .exe")
class Contract(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="strata-native-")
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.helpers = self.dir / "helpers"
        self.helpers.mkdir()
        self.ran = self.dir / "ran.txt"
        self.model = self.dir / "model.gguf"
        self.model.write_bytes(gguf_bytes(["IQ3_S"]))
        env = mock.patch.dict(os.environ, {native_helpers.DIR_ENV: str(self.helpers)})
        env.start()
        self.addCleanup(env.stop)

    def helper(self, body: str, where: Path | None = None) -> Path:
        """A stand-in strata-gguf: records that it ran, then runs `body` (Python) with `argv` in scope."""
        path = (where or self.helpers) / "strata-gguf"
        path.write_text(f"#!{sys.executable}\n"
                        "import json, sys, time\n"
                        f"open({str(self.ran)!r}, 'a').write('ran\\n')\n"
                        "argv = sys.argv[1:]\n"
                        + body, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def answer(self, result: dict) -> str:
        return f"print(json.dumps({{'protocol': 1, 'ok': True, 'result': json.loads({json.dumps(result)!r})}}))\n"

    def ran_count(self) -> int:
        return len(self.ran.read_text().splitlines()) if self.ran.exists() else 0

    def test_never_found_on_path(self):
        elsewhere = self.dir / "elsewhere"
        elsewhere.mkdir()
        self.helper(self.answer(VALID), where=elsewhere)
        with mock.patch.dict(os.environ, {"PATH": str(elsewhere) + os.pathsep + os.environ.get("PATH", "")}):
            with self.assertRaisesRegex(ProfileError, "cargo install --locked --root terminal --path terminal/crates/strata-gguf"):
                gguf_preflight.inspect_metadata(self.model)
        self.assertEqual(self.ran_count(), 0)

    def test_a_valid_answer_is_used(self):
        self.helper("assert argv[:3] == ['--strata-protocol', '1', 'inspect'], argv\n" + self.answer({**VALID, "architecture": "from-helper"}))
        self.assertEqual(gguf_preflight.inspect_metadata(self.model)["architecture"], "from-helper")
        self.assertEqual(self.ran_count(), 1)

    def broken(self, body: str, words: str = "does not follow its protocol"):
        self.helper(body)
        with self.assertRaisesRegex(ProfileError, words):
            gguf_preflight.inspect_metadata(self.model)
        self.assertEqual(self.ran_count(), 1)

    def test_timeout(self):
        with mock.patch.object(native_helpers, "DEFAULT_TIMEOUT", 1.0):
            self.broken("time.sleep(30)\n", "did not answer in time")

    def test_crash(self):
        self.broken("raise SystemExit(70)\n")

    def test_not_json(self):
        self.broken("print('GGUF ok')\n")

    def test_trailing_data(self):
        self.broken("print(json.dumps({'protocol': 1, 'ok': True, 'result': {}}) + ' {}')\n")

    def test_duplicate_keys(self):
        self.broken("print('{\"protocol\": 1, \"protocol\": 1, \"ok\": true, \"result\": {}}')\n")

    def test_nan(self):
        self.broken("print('{\"protocol\": 1, \"ok\": true, \"result\": {\"x\": NaN}}')\n")

    def test_another_protocol(self):
        self.broken(self.answer(VALID).replace("'protocol': 1", "'protocol': 2"))

    def test_a_result_of_another_shape(self):
        self.broken("print(json.dumps({'protocol': 1, 'ok': True, 'result': {'architecture': 'x'}}))\n")

    def test_a_bool_where_a_count_belongs(self):
        self.broken(self.answer({**VALID, "tensor_count_reported": True}))

    def test_too_much_output(self):
        with mock.patch.object(native_helpers, "MAX_OUTPUT", 1 << 10):
            self.broken("sys.stdout.write(' ' * (2 << 10) + '{}')\n")

    def test_a_refusal_is_the_programs_own_message(self):
        self.helper("print(json.dumps({'protocol': 1, 'ok': False, 'error': {'code': 5, 'message': 'GGUF tensor byte ranges overlap'}}))\n")
        with self.assertRaisesRegex(ProfileError, "^GGUF tensor byte ranges overlap$"):
            gguf_preflight.inspect_metadata(self.model)

    def test_the_python_side_checks_links_and_regular_files_first(self):
        self.helper(self.answer(VALID))
        with self.assertRaises(ProfileError):
            gguf_preflight.inspect_metadata(self.dir / "missing.gguf")
        self.assertEqual(self.ran_count(), 0)

    def test_the_general_name_never_raises(self):
        self.helper("raise SystemExit(70)\n")
        self.assertIsNone(gguf_preflight.general_name(self.model))


@unittest.skipIf(os.name == "nt", "script stand-ins for the program; the Windows program needs a real .exe")
class LongCommands(unittest.TestCase):
    """native_helpers.stream: events before the answer, no time limit, and a stop asked by closing the command's input."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="strata-stream-")
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.programs = os.environ.get(native_helpers.DIR_ENV)        # where the real programs are (tools/check builds them elsewhere)
        env = mock.patch.dict(os.environ, {native_helpers.DIR_ENV: str(self.dir)})
        env.start()
        self.addCleanup(env.stop)

    def helper(self, body: str) -> None:
        """A stand-in strata-test that runs `body` (Python) with `event` and `answer` in scope."""
        path = self.dir / "strata-test"
        path.write_text(f"#!{sys.executable}\n"
                        "import json, os, sys, time\n"
                        "def event(e): print(json.dumps({'protocol': 1, 'event': e}), flush=True)\n"
                        "def answer(r): print(json.dumps({'protocol': 1, 'ok': True, 'result': r}), flush=True)\n"
                        + body, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    def run_it(self, on_event=None):
        seen = []
        result = native_helpers.stream("test", "go", [], validate=lambda r: isinstance(r, dict),
                                       validate_event=lambda e: isinstance(e, dict) and set(e) == {"n"},
                                       on_event=on_event or seen.append)
        return result, seen

    def test_events_then_the_answer(self):
        self.helper("for n in range(3):\n    event({'n': n})\nanswer({'sid': os.getsid(0)})\n")
        result, seen = self.run_it()
        self.assertEqual(seen, [{"n": 0}, {"n": 1}, {"n": 2}])
        self.assertNotEqual(result["sid"], os.getsid(0))           # its own session: Ctrl+C in the terminal reaches this process only

    def test_broken_streams(self):
        for body in ("event({'other': 1})\nanswer({})\n",          # not one of its events
                     "answer({})\nevent({'n': 1})\n",              # more after the answer
                     "sys.stdout.write('x' * (2 << 20))\n",         # a line too long
                     "event({'n': 1})\n",                           # no answer
                     "print('{\"protocol\": 1, \"event\": {\"n\": NaN}}')\nanswer({})\n"):
            self.helper(body)
            with self.assertRaisesRegex(native_helpers.HelperError, "does not follow its protocol", msg=body):
                self.run_it()

    def test_a_refusal_keeps_its_code(self):
        self.helper("print(json.dumps({'protocol': 1, 'ok': False, 'error': {'code': 130, 'message': 'stopped'}}))\n")
        with self.assertRaises(native_helpers.HelperError) as caught:
            self.run_it()
        self.assertEqual((caught.exception.code, caught.exception.message), (native_helpers.STOPPED, "stopped"))

    def test_ctrl_c_closes_its_input_and_it_ends_cleanly(self):
        marker = self.dir / "ended.txt"
        self.helper("event({'n': 1})\nsys.stdin.read()\n"
                    f"open({str(marker)!r}, 'w').write('clean')\n"
                    "print(json.dumps({'protocol': 1, 'ok': False, 'error': {'code': 130, 'message': 'stopped'}}))\n")

        def interrupt(_event):
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_it(interrupt)
        self.assertEqual(marker.read_text(), "clean")

    def test_a_callers_stop_closes_its_input_after_an_event(self):
        marker = self.dir / "ended.txt"
        self.helper("event({'n': 1})\nsys.stdin.read()\n"
                    f"open({str(marker)!r}, 'w').write('clean')\n"
                    "print(json.dumps({'protocol': 1, 'ok': False, 'error': {'code': 130, 'message': 'stopped'}}))\n")
        asked = []
        with self.assertRaises(native_helpers.HelperError) as caught:
            native_helpers.stream("test", "go", [], validate=lambda r: True, validate_event=lambda e: True, on_event=asked.append,
                                  stop=lambda: True)
        self.assertEqual((asked, caught.exception.code), ([{"n": 1}], native_helpers.STOPPED))
        self.assertEqual(marker.read_text(), "clean")

    def test_the_real_strata_fetch_hashes_a_file(self):
        with mock.patch.dict(os.environ):
            if self.programs is None:
                os.environ.pop(native_helpers.DIR_ENV)
            else:
                os.environ[native_helpers.DIR_ENV] = self.programs
            data = os.urandom(3 << 20)
            path = self.dir / "file.bin"
            path.write_bytes(data)
            seen = []
            self.assertEqual(fetch.sha256(path, seen.append), (hashlib.sha256(data).hexdigest(), len(data)))
            self.assertEqual(seen, [len(data)])
            with self.assertRaisesRegex(OSError, "cannot read"):
                fetch.sha256(self.dir / "missing.bin")


@unittest.skipIf(os.name == "nt", "script stand-ins for the program; the Windows program needs a real .exe")
class Sessions(unittest.TestCase):
    """native_helpers.Session: one process answers question after question, under the bounds of `call`, and is started again after a
    death or a broken answer."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="strata-session-")
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.starts = self.dir / "starts.txt"
        env = mock.patch.dict(os.environ, {native_helpers.DIR_ENV: str(self.dir)})
        env.start()
        self.addCleanup(env.stop)
        self.session = native_helpers.Session("test")
        self.addCleanup(self.session.close)

    def helper(self, body: str) -> None:
        """A stand-in strata-test in session mode: counts its starts, then runs `body` (Python) for each question `q`."""
        path = self.dir / "strata-test"
        path.write_text(f"#!{sys.executable}\n"
                        "import json, sys, time\n"
                        f"open({str(self.starts)!r}, 'a').write('start\\n')\n"
                        "assert sys.argv[1:] == ['--strata-protocol', '1', 'session'], sys.argv\n"
                        "def answer(r): print(json.dumps({'protocol': 1, 'ok': True, 'result': r}), flush=True)\n"
                        "for line in sys.stdin:\n"
                        "    q = json.loads(line)\n"
                        + "".join(f"    {part}\n" for part in body.splitlines()), encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    def ask(self, args, **kw):
        return self.session.ask("echo", args, validate=lambda r: isinstance(r, dict), **kw)

    def start_count(self) -> int:
        return len(self.starts.read_text().splitlines()) if self.starts.exists() else 0

    def test_one_process_answers_every_question(self):
        self.helper("answer({'command': q['command'], 'args': q['args']})")
        self.assertEqual([self.ask({"n": n}) for n in range(3)], [{"command": "echo", "args": {"n": n}} for n in range(3)])
        self.assertEqual(self.start_count(), 1)

    def test_a_refusal_keeps_its_message_and_code_and_the_process(self):
        self.helper("print(json.dumps({'protocol': 1, 'ok': False, 'error': {'code': 3, 'message': 'no such quant'}}), flush=True)")
        for _ in range(2):
            with self.assertRaises(native_helpers.HelperError) as caught:
                self.ask({})
            self.assertEqual((caught.exception.code, caught.exception.message), (3, "no such quant"))
        self.assertEqual(self.start_count(), 1)

    def test_a_process_that_died_is_started_again(self):
        self.helper("answer({})\nsys.exit(0)")
        self.assertEqual([self.ask({}) for _ in range(2)], [{}, {}])
        self.assertEqual(self.start_count(), 2)

    def test_a_line_that_is_not_json_or_none_in_time_ends_the_process(self):
        for body, words in (("print('not json', flush=True)", "does not follow its protocol"),
                            ("time.sleep(30)", "did not answer in time")):
            self.helper(body)
            with self.assertRaisesRegex(native_helpers.HelperError, words):
                self.ask({}, timeout=1.0)
        self.helper("answer({'fine': True})")
        self.assertEqual(self.ask({}), {"fine": True})
        self.assertEqual(self.start_count(), 3)

    def test_a_result_of_another_shape(self):
        self.helper("answer([])")
        with self.assertRaisesRegex(native_helpers.HelperError, "does not follow its protocol"):
            self.ask({})

    def test_nan_never_leaves_python(self):
        self.helper("answer({})")
        with self.assertRaises(ValueError):
            self.ask({"x": float("nan")})
        self.assertEqual(self.start_count(), 0)


class StrictJson(unittest.TestCase):
    """The parser is Python's own: the two losses found in the custom parser of #5972 / #5975 cannot happen here."""

    def test_an_escaped_surrogate_pair_survives(self):
        self.assertEqual(native_helpers.parse('{"name": "GPU \\ud83d\\ude80"}')["name"], "GPU \U0001F680")

    def test_a_large_integer_is_exact(self):
        self.assertEqual(native_helpers.parse('{"n": 9007199254740993}')["n"], 9007199254740993)

    def test_only_one_object(self):
        for bad in ('[1]', '{"a": 1} {"b": 2}', '{"a": Infinity}', '{"a": 1, "a": 2}'):
            with self.assertRaises(ValueError, msg=bad):
                native_helpers.parse(bad)


if __name__ == "__main__":
    unittest.main()
