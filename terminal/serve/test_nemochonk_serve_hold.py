"""Python-side `GEN hold=N:ID` support for Mistral 5 NemoChonk thinking budget.

    python -m unittest serve/test_nemochonk_serve_hold.py
"""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import frontend, nemochonk_dialect  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import HOLD_KEY, ByteTokenizer, Service, StrataEngine  # noqa: E402

TEMPLATE = ROOT / "tests" / "data" / "nemochonk" / "chat_template.jinja"


class NemochonkHoldTokenizer(ByteTokenizer):
    SPECIALS = [
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "[THINK]",
        "[/THINK]",
        "[TOOL_CALLS]",
        "[ARGS]",
    ]
    special_ids = {"bos": 256, "eos": 257}


class HoldCapableNemochonkEngine:
    nemochonk_engine = True
    batch = 0
    can_hold = True
    can_hold_batch = False
    max_context = 65536

    def __init__(self, tok: NemochonkHoldTokenizer):
        self.tok = tok
        self.last = {}
        self.seen_samplings: list[dict] = []
        self.prompts: list[list[int]] = []
        self.active_prefix: list[int] = []
        self.reused_counts: list[int] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        ids_list = list(ids)
        self.prompts.append(ids_list)
        self.seen_samplings.append(dict(sampling or {}))
        # Simulate NcEngine::reuse_prefix fast path: active_prefix must match ids_list[:len(active_prefix)].
        reused = 0
        if (self.active_prefix and len(self.active_prefix) < len(ids_list)
                and ids_list[:len(self.active_prefix)] == self.active_prefix):
            reused = len(self.active_prefix)
        self.reused_counts.append(reused)

        hold = (sampling or {}).get(HOLD_KEY)
        if len(self.prompts) == 1:
            reply = "[THINK]" + ("a" * 30) + "[/THINK]Final answer.</s>"
        else:
            reply = "Wrapped answer.</s>"
        out = self.tok.encode(reply, parse_special=True)

        hold_n, hold_id = hold if isinstance(hold, tuple) and len(hold) == 2 else (None, None)
        emitted = []
        finish = "stop"
        try:
            for t in out[:max_new]:
                if cancel.is_set():
                    finish = "stopped"
                    break
                emitted.append(t)
                yield t
                if hold_n is not None and t == hold_id:
                    hold_n = None
                if t == self.tok.special_ids["eos"]:
                    finish = "stop"
                    break
                if hold_n is not None and len(emitted) >= hold_n:
                    finish = "hold"
                    break
        finally:
            # Active KV state holds prompt + all emitted tokens except the last unforwarded one.
            self.active_prefix = ids_list + emitted[:-1]
            self.last = {"finish": finish, "prompt": len(ids_list), "gen": len(emitted), "reused": reused}


class TestNemochonkServeHold(unittest.TestCase):
    def test_sampling_keys_emits_hold_for_nemochonk(self):
        keys = StrataEngine.sampling_keys(
            {"temperature": 0.6, HOLD_KEY: (4096, 35)},
            nemochonk=True,
        )
        self.assertIn("temperature=0.6", keys)
        self.assertIn("hold=4096:35", keys)

        # Invalid or zero hold values are omitted.
        self.assertNotIn("hold=", StrataEngine.sampling_keys({HOLD_KEY: (0, 35)}, nemochonk=True))
        self.assertNotIn("hold=", StrataEngine.sampling_keys({HOLD_KEY: (10, -1)}, nemochonk=True))
        self.assertNotIn("hold=", StrataEngine.sampling_keys({HOLD_KEY: (True, 35)}, nemochonk=True))

    def test_service_sends_nemochonk_think_close_id_in_hold_and_reuses_prefix(self):
        tok = NemochonkHoldTokenizer()
        think_close_id = tok.encode(nemochonk_dialect.THINK_CLOSE, parse_special=True)
        self.assertEqual(len(think_close_id), 1)
        # Confirm </think> is NOT a single special token in NemoChonk's tokenizer.
        self.assertGreater(len(tok.encode("</think>", parse_special=True)), 1)

        eng = HoldCapableNemochonkEngine(tok)
        svc = Service(eng, tok, ChatTemplate(TEMPLATE), "nemochonk-test")
        prev_family = frontend._FAMILY
        self.addCleanup(frontend.use_family, prev_family)
        svc.set_family("nemochonk")

        ids, thinking, max_new = svc.prepare(
            [{"role": "user", "content": "Solve this."}],
            None,
            {"reasoning_effort": "low"},
            max_new=256,
        )
        budget = 8
        events = []
        for kind, payload in svc.run(
            ids,
            thinking,
            None,
            max_new,
            {"temperature": 0.0, "reasoning_budget_tokens": budget},
            threading.Event(),
        ):
            if kind == "event":
                events.append(payload)

        self.assertEqual(len(eng.seen_samplings), 2)
        self.assertEqual(eng.seen_samplings[0].get(HOLD_KEY), (budget, think_close_id[0]))
        self.assertNotIn(HOLD_KEY, eng.seen_samplings[1])
        # Wrap-up pass continues directly from prompt + budget - 1 (zero re-prefill).
        self.assertEqual(eng.reused_counts[1], len(ids) + budget - 1)
        content = "".join(e.text for e in events if e.kind == "content" and e.text)
        self.assertIn("Wrapped answer.", content)


if __name__ == "__main__":
    unittest.main()
