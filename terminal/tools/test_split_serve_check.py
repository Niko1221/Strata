"""Exercise the handoff verifier through the production SplitEngine with CPU stand-ins for the cards."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import split_serve_check as check
from serve.test_split import FakeEngine


class Card(FakeEngine):
    def generate(self, *args, **kwargs):
        yield from super().generate(*args, **kwargs)
        self.reused = self.last["reused"]

    def session_file(self, action, path):
        if action == "restore" and not Path(path).exists():
            raise check.srv.SessionRefused("io", "missing file")
        return super().session_file(action, path)


class Handoff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(FakeEngine.files.clear)
        self.cfg = dict(prompts=tmp.name, dir=tmp.name, session_dir=tmp.name, prefill_gpu=0, decode_gpu=1,
                        min_prompt_tokens=3, args=["--prompt-cache", "1"])
        self.args = SimpleNamespace(prompt=4, tokens=3, out=Path(tmp.name) / "result.json")
        (Path(tmp.name) / "pp_4.txt").write_text("3,4,5,6")
        self.ref, self.p, self.d = Card("ref"), Card("p"), Card("d")

    def check_result(self, expected):
        with patch.object(check, "make_engine", side_effect=[self.ref, self.p, self.d]):
            self.assertEqual(check.cmd_handoff(self.args, self.cfg), expected)
        self.assertFalse(any(c.alive() for c in (self.ref, self.p, self.d)))
        self.assertFalse(list(Path(self.cfg["dir"]).glob("*.session")))
        return json.loads(self.args.out.read_text())

    def test_real_transfer_then_refused_restore(self):
        result = self.check_result(0)
        transfer, fallback = result["transfer"], result["fallback"]
        self.assertEqual(transfer["resumed"], 3)
        self.assertEqual(transfer["delta"], dict(requests=1, handed_over=1, fallbacks=0, short=0, bytes=1000))
        self.assertEqual(fallback["delta"], dict(requests=1, handed_over=0, fallbacks=1, short=0, bytes=0))
        self.assertEqual(fallback["refusal"], "io")
        self.assertEqual(self.d.log, [("generate", 4, 3), ("generate", 4, 0)])

    def test_short_prompt_rejected_before_loading(self):
        self.cfg["min_prompt_tokens"] = 4
        with patch.object(check, "make_engine") as start, self.assertRaises(SystemExit):
            check.cmd_handoff(self.args, self.cfg)
        start.assert_not_called()

    def test_identical_tokens_on_short_route_are_insufficient(self):
        self.p.up = False
        result = self.check_result(1)
        for name in ("transfer", "fallback"):
            self.assertEqual(result[name]["delta"]["short"], 1)
            self.assertTrue(result[name]["continuation_equal"])
            self.assertFalse(result[name]["ok"])

    def test_save_failure_is_not_the_forced_restore_refusal(self):
        self.p.fail_save = check.srv.SessionRefused("io", "save failed")
        row = self.check_result(1)["fallback"]
        self.assertEqual(row["delta"]["fallbacks"], 1)
        self.assertFalse(row["ok"])

    def test_partial_restore_counted_as_handed_over_is_not_enough(self):
        restore = self.d.session_file

        def partial(action, path):
            return dict(restore(action, path), tokens=2)

        with patch.object(self.d, "session_file", partial):
            row = self.check_result(1)["transfer"]
        self.assertEqual(row["delta"]["handed_over"], 1)
        self.assertFalse(row["ok"])

    def test_zero_saved_bytes(self):
        save = self.p.session_file
        with patch.object(self.p, "session_file", lambda *args: dict(save(*args), bytes=0)):
            self.assertFalse(self.check_result(1)["transfer"]["ok"])

    def test_restore_without_decoder_reuse(self):
        restore = self.d.session_file

        def drop_session(action, path):
            result = restore(action, path)
            self.d.session.clear()
            return result

        with patch.object(self.d, "session_file", drop_session):
            row = self.check_result(1)["transfer"]
        self.assertEqual((row["restored"]["tokens"], row["resumed"]), (3, 0))
        self.assertFalse(row["ok"])

    def test_wrong_fallback_continuation(self):
        generate = self.d.generate

        def corrupt(ids, *args, **kwargs):
            for token in generate(ids, *args, **kwargs):
                yield token + 1 if ids[0] == 1 else token

        with patch.object(self.d, "generate", corrupt):
            result = self.check_result(1)
        self.assertTrue(result["transfer"]["ok"])
        self.assertFalse(result["fallback"]["continuation_equal"])

    def test_empty_continuations_do_not_pass(self):
        self.ref.answer = self.d.answer = 0
        result = self.check_result(1)
        self.assertFalse(result["transfer"]["continuation_equal"])
        self.assertFalse(result["fallback"]["continuation_equal"])

    def test_memory_guard_uses_available_inventory(self):
        with patch.object(check, "ram_gib", return_value=(128, 7.5)):
            with self.assertRaisesRegex(SystemExit, "only 7.5 GiB"):
                check.make_engine(self.cfg, 0, "never")
