"""ai-factory (dsh, 2026-12-19): a call held in the reasoning goes out with the spelling remap and the alias receipt.

A call the model writes with no reasoning before it is held whole by the parser (#804) and delivered at the
turn's end as it was read: the client's binding refused a path-only write ("missing required property
file_path"), while the same call with a `</think>` before it went out remapped (test_streamed_call_whole's
REMAPPED).  A held call now takes the road an announced call takes: _resolved_call - the spelling remap
(path -> file_path), the alias receipt, the same conflict and missing-parameter diagnostics.

    python -m unittest serve.test_bare_call_alias_remap -v
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import serve.server as S  # noqa: E402
from serve import test_streamed_call_whole as W  # noqa: E402
from serve.frontend import OutputParser  # noqa: E402

PROPS = W.PROPS
REQUIRED = W.REQUIRED
# The same path-only write call, bare (no reasoning before it: the parser holds it, #804) and with the
# `</think>` an announced call carries.
BARE = ("<tool_call>\n<function=write>\n<parameter=path>\nnotes.txt\n</parameter>\n"
        "<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>")
ANNOUNCED = "</think>\n\n" + BARE


def parser():
    return OutputParser(thinking=True, tools=[{"name": "write", "parameters": {
        "properties": PROPS, "required": REQUIRED}}], stream_tools=True, recover=True)


class HeldCallGoesOutRemapped(unittest.TestCase):
    def test_a_bare_path_only_call_is_delivered_remapped_with_its_receipt(self):
        for step in (1, 7, 10_000):
            with self.subTest(step=step):
                p = parser()
                evs = []
                for i in range(0, len(BARE), step):
                    evs += p.feed(BARE[i:i + step])
                evs += p.finish()
                # a held call is never announced while it is written (#804): the one tool_call is its delivery
                self.assertEqual([e.kind for e in evs if e.kind in ("tool_start", "tool_args")], [])
                final = [e.call for e in evs if e.kind == "tool_call"]
                self.assertEqual([c.name for c in final], ["write"])
                self.assertEqual(final[0].arguments, {"file_path": "notes.txt", "content": "hello"})
                receipts = [e.text for e in evs if e.kind == "reasoning" and "[Strata tool alias]" in e.text]
                self.assertEqual(len(receipts), 1)
                self.assertEqual(json.loads(receipts[0].split("[Strata tool alias] ", 1)[1])["parameters"],
                                 {"path": "file_path"})

    def test_an_announced_call_keeps_its_remap(self):
        # the road that already worked (test_streamed_call_whole's REMAPPED) is unchanged
        for step in (1, 10_000):
            with self.subTest(step=step):
                p = parser()
                evs = []
                for i in range(0, len(ANNOUNCED), step):
                    evs += p.feed(ANNOUNCED[i:i + step])
                evs += p.finish()
                final = [e.call for e in evs if e.kind == "tool_call"]
                self.assertEqual([c.name for c in final], ["write"])
                self.assertEqual(final[0].arguments, {"file_path": "notes.txt", "content": "hello"})


class TheRemappedCallOnTheWire(unittest.TestCase):
    def test_a_bare_path_only_call_comes_out_remapped_on_all_three_apis(self):
        for (api, stream), (finish, calls) in W.answers(BARE).items():
            with self.subTest(api=api, stream=stream):
                self.assertEqual([c[1] for c in calls], ["write"], calls)
                self.assertEqual(json.loads(calls[0][2]), {"file_path": "notes.txt", "content": "hello"})
                self.assertEqual(finish, W.CALL_FINISH[api])


if __name__ == "__main__":
    unittest.main()