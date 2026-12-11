"""serve/test_qwen4_strict_thinking.py - #9245: the Qwen4 dead turn during long thinking.

Qwen4 samples <|endoftext|> (248044) in the middle of the reasoning as "document done".  248044 is one of the
family's stop ids, so the turn ends right there and the answer is lost - an empty turn (the reporter's #9245).
`qwen4_strict_thinking` (run config, default off) makes only <|im_end|> (248046) end a turn, and a stop token
sampled while the parser is still in the thinking is dropped so the turn runs to its real end.  Default off: the
stop ids stay {248046, 248044} and the engine's eos is untouched - byte-identical to before.

    python -m unittest serve.test_qwen4_strict_thinking -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import frontend as FE                                    # noqa: E402
from serve import runconfig, server                                 # noqa: E402
from serve.frontend import ChatTemplate                             # noqa: E402
from serve.test_thinking_hold import ThinkTokenizer, WindowEngine   # noqa: E402


class PadEngine(WindowEngine):
    """WindowEngine that samples <|endoftext|> (248044) in the middle of the thinking, right before </think> - the
    #9245 symptom.  The pad is a raw id the stub tokenizer does not map, so it reaches the server's stop check and
    nowhere else: a dropped id is never fed to the detokenizer, so it needs no token of its own."""

    PAD = 248044

    def _model(self, ids):
        full = super()._model(ids)
        if self.think_end in full:
            i = full.index(self.think_end)
            return full[:i] + [self.PAD] + full[i:]
        return full


class StrictStopIds(unittest.TestCase):
    """set_family: ON keeps both stop ids and points the batch engine's eos at <|im_end|> (248046) alone; OFF leaves
    both stop ids and the engine's eos untouched.  The single-stream turn drops 248044 mid-thinking at the stop check."""

    def setUp(self):
        FE.use_family(None)                       # set_family sets the frontend's global family; leave it as found
        self.addCleanup(FE.use_family, None)

    def _svc(self, strict, engine=None):
        svc = object.__new__(server.Service)      # the ServiceHooks pattern (test_qwen4_render): no engine, no run
        svc.hy4 = False
        svc.template = None
        svc.stop_ids = {248046}
        svc.family = None
        svc.qwen4_strict_thinking = strict
        if engine is not None:
            svc.engine = engine
        return svc

    def test_off_keeps_both_stop_ids(self):
        svc = self._svc(False)
        svc.set_family("qwen4")
        self.assertEqual(svc.stop_ids, {248046, 248044})

    def test_off_leaves_the_engine_eos_alone(self):
        engine = object.__new__(server.StrataEngine)
        svc = self._svc(False, engine)
        svc.set_family("qwen4")
        self.assertEqual(svc.stop_ids, {248046, 248044})
        self.assertFalse(hasattr(engine, "_model_eos_ids"))

    def test_on_keeps_the_stop_ids_and_points_the_engine_batch_eos_at_im_end(self):
        engine = object.__new__(server.StrataEngine)
        svc = self._svc(True, engine)
        svc.set_family("qwen4")
        self.assertEqual(svc.stop_ids, {248046, 248044})   # the single-stream guard needs 248044 here to drop it mid-thinking
        self.assertEqual(engine._model_eos_ids, {248046})  # batch slots stop only on <|im_end|>


class StrictGeneration(unittest.TestCase):
    """The single-stream turn: with the flag on, a pad sampled mid-thinking is dropped and the answer arrives."""

    def setUp(self):
        FE.use_family(None)                       # the main template's branch: thinking is on by default
        self.addCleanup(FE.use_family, None)

    def _start(self, strict):
        tok = ThinkTokenizer()
        engine = PadEngine(tok)
        svc = server.Service(engine, tok, ChatTemplate(TERMINAL / "serve" / "chat_template.jinja"))
        svc.stop_ids = {248046, 248044}           # the qwen4 family's stop ids; 248044 is the pad that ends the turn
        svc.qwen4_strict_thinking = strict
        httpd = server.serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def _chat(self):
        body = {"model": "m", "messages": [{"role": "user", "content": "2+2?"}], "max_tokens": 400}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            msg = json.loads(r.read().decode())["choices"][0]["message"]
        return msg.get("reasoning_content"), msg.get("content")

    def test_off_the_pad_ends_the_turn_and_the_answer_is_lost(self):
        self._start(False)
        _, content = self._chat()
        self.assertFalse(content)                 # the #9245 symptom: a dead turn, no answer

    def test_on_the_pad_is_dropped_and_the_answer_arrives(self):
        self._start(True)
        _, content = self._chat()
        self.assertEqual(content, WindowEngine.ANSWER)


class StrictRunconfig(unittest.TestCase):
    """The run config: the two keys are editable, checked and shown like the others."""

    def test_the_two_keys_are_editable(self):
        self.assertEqual(runconfig.SPEC["qwen4_strict_thinking"], "bool")
        self.assertEqual(runconfig.SPEC["eos_ids"], ("arg", "--eos-ids"))

    def test_apply_sets_the_key_and_the_engine_flag(self):
        new, changed = runconfig.apply({"args": ["--pack", "q2_0"]},
                                       {"qwen4_strict_thinking": True, "eos_ids": 248046})
        self.assertEqual(sorted(changed), ["eos_ids", "qwen4_strict_thinking"])
        self.assertIs(new["qwen4_strict_thinking"], True)
        self.assertEqual(new["args"][-2:], ["--eos-ids", "248046"])
        got = {k["key"]: k for k in runconfig.view(new, "x/strata-q2_0.json")["keys"]}
        self.assertIs(got["qwen4_strict_thinking"]["value"], True)
        self.assertEqual(got["eos_ids"]["value"], 248046)

    def test_a_non_bool_is_refused(self):
        with self.assertRaises(ValueError):
            runconfig.apply({"args": []}, {"qwen4_strict_thinking": "yes"})


if __name__ == "__main__":
    unittest.main()
