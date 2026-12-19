"""Tests for opt-in STRATA_COALESCE_COLD_ONLY gating in StrataEngine._coalesce.

    python -m unittest serve.test_coalesce_cold_only
"""
from __future__ import annotations

import collections
import os
import threading
import time
import unittest
from unittest import mock

from serve import server


def _make_coalesce_engine(slots: int = 4) -> server.StrataEngine:
    e = server.StrataEngine.__new__(server.StrataEngine)
    e.batch = slots
    e.slot_busy = [False] * slots
    e.slot_claims = set()
    e.slot_held = [[] for _ in range(slots)]
    e.slot_prompt = [[] for _ in range(slots)]
    e.slot_live = [None] * slots
    e.slot_cv = threading.Condition()
    e.arrivals = collections.deque(maxlen=64)
    e.wait_lens = []
    e.sent: list[str] = []
    e.TURN_ID = 151644
    e.BRANCH_BOUNDARY_MIN = 256
    e.pick_slot = lambda prompt: next(
        (i for i in range(e.batch) if not e.slot_busy[i] and i not in e.slot_claims),
        None,
    )
    e._send = e.sent.append
    return e


def _queue_follower(e: server.StrataEngine, prompt: list[int]) -> threading.Event:
    req = threading.Event()
    now = time.monotonic()
    e.arrivals.append(now)
    e.wait_lens.append([len(prompt), now, True, prompt, req])
    return req


class CoalesceColdOnlyTests(unittest.TestCase):
    def setUp(self):
        self._old_co = server.COALESCE_PREFILL
        self._old_wait = server.COALESCE_WAIT_MS
        self._old_tok = server.COALESCE_TOKENS
        self._old_min = server.COALESCE_MIN_REQS
        server.COALESCE_PREFILL = 4
        server.COALESCE_WAIT_MS = 0
        server.COALESCE_TOKENS = 16384
        server.COALESCE_MIN_REQS = 2

    def tearDown(self):
        server.COALESCE_PREFILL = self._old_co
        server.COALESCE_WAIT_MS = self._old_wait
        server.COALESCE_TOKENS = self._old_tok
        server.COALESCE_MIN_REQS = self._old_min

    def test_default_off_matches_unconditional_coalesce(self):
        for val in (None, "0", "off", "false"):
            e = _make_coalesce_engine(4)
            e.slot_live[0] = {"state": "decoding"}
            e.slot_busy[0] = True
            e.slot_held[1] = list(range(1000))
            lead = list(range(100))
            follower = list(range(1000)) + [9001, 9002]
            req_lead = threading.Event()
            e.arrivals.append(time.monotonic())
            req_f = _queue_follower(e, follower)
            env = {} if val is None else {"STRATA_COALESCE_COLD_ONLY": val}
            with mock.patch.dict(os.environ, env, clear=False):
                if val is None:
                    os.environ.pop("STRATA_COALESCE_COLD_ONLY", None)
                e._coalesce(req_lead, lead)
            self.assertEqual(len(e.sent), 1, f"expected BCO when val={val!r}")
            self.assertTrue(e.sent[0].startswith("BCO "))
            self.assertTrue(getattr(req_f, "_strata_co", False))

    def test_cold_only_skips_active_decoding_before_and_after_wait(self):
        e = _make_coalesce_engine(4)
        e.slot_live[0] = {"state": "decoding"}
        e.slot_busy[0] = True
        lead = list(range(1, 2101))
        follower = list(range(5001, 7101))
        req_lead = threading.Event()
        e.arrivals.append(time.monotonic())
        req_f = _queue_follower(e, follower)
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_COLD_ONLY": "1"}):
            e._coalesce(req_lead, lead)
        self.assertEqual(e.sent, [])
        self.assertFalse(getattr(req_f, "_strata_co", False))

        # Transition to decoding during COALESCE_WAIT_MS must abort before sending BCO.
        e2 = _make_coalesce_engine(4)
        lead2 = list(range(1, 2101))
        follower2 = list(range(5001, 7101))
        req_lead2 = threading.Event()
        e2.arrivals.append(time.monotonic())
        req_f2 = _queue_follower(e2, follower2)
        server.COALESCE_WAIT_MS = 5

        def start_decode(_secs: float):
            with e2.slot_cv:
                e2.slot_live[0] = {"state": "decoding"}

        with (
            mock.patch.dict(os.environ, {"STRATA_COALESCE_COLD_ONLY": "1"}),
            mock.patch.object(server.time, "sleep", side_effect=start_decode),
        ):
            e2._coalesce(req_lead2, lead2)
        self.assertEqual(e2.sent, [])
        self.assertFalse(getattr(req_f2, "_strata_co", False))

    def test_cold_only_gates_short_and_warm_prompts_allows_small_shared_header(self):
        e = _make_coalesce_engine(4)
        # Slot 0 holds a 1024-token cached prompt; slot 1 holds a 300-token system header.
        e.slot_held[0] = list(range(10000, 11024))
        e.slot_held[1] = list(range(20000, 20300))

        # Lead < 2048 tokens -> refused.
        e.arrivals.append(time.monotonic())
        _queue_follower(e, list(range(30000, 32100)))
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_COLD_ONLY": "1"}):
            e._coalesce(threading.Event(), list(range(1, 2048)))
        self.assertEqual(e.sent, [])

        # Warm lead (prefix 1024 >= 512) -> refused.
        e.wait_lens.clear()
        warm_lead = e.slot_held[0] + list(range(40000, 42500))
        _queue_follower(e, list(range(30000, 32100)))
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_COLD_ONLY": "1"}):
            e._coalesce(threading.Event(), warm_lead)
        self.assertEqual(e.sent, [])

        # Cold lead with 300-token shared header (< 512) and >= 2048 unread:
        # picks only the cold follower; skips short (< 2048) and warm (prefix >= 512).
        e.wait_lens.clear()
        lead_ok = e.slot_held[1] + list(range(50000, 52100))
        req_short = _queue_follower(e, list(range(60000, 61500)))
        req_warm = _queue_follower(e, e.slot_held[0] + list(range(70000, 72500)))
        req_cold = _queue_follower(e, e.slot_held[1] + list(range(80000, 82100)))
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_COLD_ONLY": "1"}):
            e._coalesce(threading.Event(), lead_ok)
        self.assertEqual(len(e.sent), 1)
        self.assertFalse(getattr(req_short, "_strata_co", False))
        self.assertFalse(getattr(req_warm, "_strata_co", False))
        self.assertTrue(getattr(req_cold, "_strata_co", False))
        self.assertEqual(getattr(req_cold, "_strata_preslot", None), 0)

    def test_cold_only_rejects_turn_boundary_warm_prefix(self):
        e = _make_coalesce_engine(4)
        # Held stream has a <|im_start|> turn boundary at index 600 (>= 512).
        e.slot_held[0] = list(range(1, 601)) + [e.TURN_ID] + list(range(9000, 9100))
        lead = list(range(50000, 52100))
        # Follower matches held stream through index 600 (turn checkpoint >= 512), then diverges.
        follower_turn_warm = list(range(1, 601)) + [e.TURN_ID] + list(range(12000, 14500))
        e.arrivals.append(time.monotonic())
        req_f = _queue_follower(e, follower_turn_warm)
        with mock.patch.dict(os.environ, {"STRATA_COALESCE_COLD_ONLY": "1"}):
            e._coalesce(threading.Event(), lead)
        self.assertEqual(e.sent, [])
        self.assertFalse(getattr(req_f, "_strata_co", False))


if __name__ == "__main__":
    unittest.main()
