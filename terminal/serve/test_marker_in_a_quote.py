"""A turn-end marker the answer ends on inside a quote is the text the model writes about, not its turn's end.

A model that is writing about the chat format quotes the marker ("the parser extracts `<|im_end|>`"), and the engine
ends the turn on the marker wherever it stands: the answer reached the client cut in the middle of a sentence. The
marker is the text the model was writing, so the reply goes on with it as text. No model is run here: the engine
replays scripts.

    python -m unittest serve.test_marker_in_a_quote
"""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import OutputParser, ends_in_a_quote  # noqa: E402
from serve.server import (IM_END, QUOTE_CONTINUE_MAX, ByteTokenizer, MockEngine,  # noqa: E402
                         Service)


class Tokenizer(ByteTokenizer):
    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class RecordingEngine(MockEngine):
    """The mock engine, keeping every prompt it was asked to continue from."""

    def __init__(self, tokenizer, scripts):
        super().__init__(tokenizer, scripts, max_context=100000)
        self.requests: list = []

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        self.requests.append(list(ids))
        yield from super().generate(ids, max_new, sampling, cancel, **kwargs)


class MarkerInAQuote(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()

    def run_reply(self, scripts, max_tokens=400):
        engine = RecordingEngine(self.tok, scripts)
        svc = Service(engine, self.tok, None)
        evs, done = [], {}
        for kind, x in svc.run(self.tok.encode("hi"), False, [], max_tokens, {}, threading.Event()):
            if kind == "event":
                evs.append(x)
            elif kind == "done":
                done = x
        text = "".join(e.text or "" for e in evs if e.kind == "content")
        return engine, text, done

    def test_what_the_answer_ends_on(self):
        for text, want in (("it extracts `", True), ("it extracts `<|im_end|>", False), ("it extracts `x`", False),
                           ("a fence:\n```", False), ('he said "', True), ("he said \"yes\"", False),
                           ("it is '", True), ("it is 'x'", False), ("", False), ("plain answer", False)):
            with self.subTest(text=text[-20:]):
                p = OutputParser(thinking=False)
                p.feed(text)
                self.assertEqual(ends_in_a_quote(p), want)

    def test_a_quote_that_closes_a_word_is_no_opening_quote(self):
        # "it's called 'strata'" ends in a quote with an odd count on its line, but that quote closes a word: a turn-end
        # marker there is the end of the turn, not a marker the model writes about
        for text in ("It's called 'strata'", "The file is James'", '他回答："', 'He said "yes"'):
            with self.subTest(text=text[-16:]):
                p = OutputParser(thinking=False)
                p.feed(text)
                self.assertFalse(ends_in_a_quote(p))

    def test_the_reply_goes_on_after_a_marker_in_a_quote(self):
        # the first pass ends where the model quotes the marker; the second one writes the rest of the sentence
        engine, text, _ = self.run_reply(["the answer is `", "` closes the mention. Done."])
        self.assertEqual(len(engine.requests), 2)
        self.assertIn("the answer is `<|im_end|>` closes the mention. Done.", text)
        # the prompt the second pass continues from carries the marker as text, not as the model's own turn-end token
        marker_as_text = self.tok.encode(IM_END, parse_special=False)
        self.assertEqual(engine.requests[1][-len(marker_as_text) - 1:],
                         self.tok.encode("`", parse_special=False) + marker_as_text)

    def test_a_plain_end_is_untouched(self):
        engine, text, done = self.run_reply(["all done here."])
        self.assertEqual(len(engine.requests), 1)
        self.assertEqual(text, "all done here.")
        self.assertEqual(done["finish"], "stop")

    def test_an_end_after_a_closed_quote_is_untouched(self):
        engine, text, _ = self.run_reply(["it is `x`."])
        self.assertEqual(len(engine.requests), 1)
        self.assertEqual(text, "it is `x`.")

    def test_each_marker_in_a_quote_is_continued(self):
        # a turn that quotes the marker twice: one continuation each, not one per pass
        engine, text, _ = self.run_reply(["the format is `", "` and `", "` closes it. Done."])
        self.assertEqual(len(engine.requests), 3)
        self.assertEqual(text, "the format is `<|im_end|>` and `<|im_end|>` closes it. Done.")

    def test_a_continuation_with_no_room_left_still_ends_the_turn(self):
        # the marker's pieces cost tokens: a reply at its cap ends there instead of going on
        engine, _, done = self.run_reply(["it is `"], max_tokens=8)
        self.assertEqual(len(engine.requests), 1)
        self.assertEqual(done["finish"], "stop")

    def test_the_continuations_are_capped(self):
        # an engine whose every turn ends inside a quote cannot keep the reply going for ever
        engine = RecordingEngine(self.tok, ["it is `"])
        svc = Service(engine, self.tok, None)
        with mock.patch("serve.server.ends_in_a_quote", return_value=True):
            for kind, x in svc.run(self.tok.encode("hi"), False, [], 2000, {}, threading.Event()):
                if kind == "done":
                    done = x
        self.assertEqual(len(engine.requests), QUOTE_CONTINUE_MAX + 1)
        self.assertEqual(done["finish"], "stop")       # the cap ends the turn, it does not hang it


if __name__ == "__main__":
    unittest.main()
