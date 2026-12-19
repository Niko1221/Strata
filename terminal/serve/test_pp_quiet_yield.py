"""Tests for immediate batch PP on_quiet() wakeup in StrataEngine._control().

    python -m unittest serve.test_pp_quiet_yield
"""
from __future__ import annotations

import collections
import queue
import threading
import time
import unittest

from serve.server import StrataEngine


def _make_batched_engine(slots: int = 2) -> StrataEngine:
    e = StrataEngine.__new__(StrataEngine)
    e.batch = slots
    e.slot_groups = 1
    e.slot_order = list(range(slots))
    e.slot_group = [0] * slots
    e.slot_busy = [False] * slots
    e.slot_claims = set()
    e.slot_releasing = set()
    e._orphan_seen = {}
    e.slot_gs = 0
    e.slot_held = [[] for _ in range(slots)]
    e.slot_prompt = [[] for _ in range(slots)]
    e.slot_used = [0.0] * slots
    e.slot_live = [None] * slots
    e.slot_q = [queue.Queue() for _ in range(slots)]
    e.slot_cv = threading.Condition()
    e.ctl = threading.Lock()
    e.ctl_epoch = 0
    e.waiting = 0
    e.admitting = 0
    e.par_counters = {"queued": 0, "queue_wait_s": 0.0}
    e.wait_lens = []
    e.arrivals = collections.deque(maxlen=64)
    e.lines = queue.Queue()
    e.gen = 1
    e.last = {}
    e._last_done = None
    e._ctl_mode = None
    e._ctl_result = None
    e._ctl_erred = False
    e._yielded = None
    e.progress = None
    e.progress_ms = 0
    e.prefill_tok_s_mean = None
    e.reused = 0
    e.info = {}
    e.can_stop = False
    e.closing = False
    e.sent: list[str] = []
    e.alive = lambda: True
    e.drafter_in_slot_zero = lambda: False
    e.inkling_keep_chats = lambda: False
    e.pen_from_key = lambda orig, cur: ""
    e._turn_in_slot = lambda prompt: False
    e._may_go_solo = lambda left, solo_again, embeddings: False
    e._send = e.sent.append
    e._send_for = lambda born, line: e.sent.append(line) if born == e.gen else None
    return e


def _wait_until(pred, timeout: float = 2.0) -> bool:
    ev = threading.Event()
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        ev.wait(0.005)
    return pred()


class PpQuietWakeupTests(unittest.TestCase):
    def test_control_pp_invokes_on_quiet_immediately_unless_stopped(self):
        e = _make_batched_engine(2)
        e._ctl_mode = "batch"
        quiet_calls = 0
        cancel = threading.Event()

        def on_quiet():
            nonlocal quiet_calls
            quiet_calls += 1

        def run():
            for _ in e._control(cancel, lambda _tok: None, on_quiet=on_quiet):
                pass

        t = threading.Thread(target=run, daemon=True)
        t.start()
        e.lines.put("PP 512 4096 100 5120.0")
        self.assertTrue(_wait_until(lambda: quiet_calls == 1))
        self.assertEqual(e.progress, (512, 4096))

        # Once cancel triggers STOP on a PP line, on_quiet must not run for that line.
        cancel.set()
        e.lines.put("PP 1024 4096 200 5120.0")
        e.lines.put("DONE 0 4096 200.0 0.0 cancel 0 0 0")
        e.lines.put("BADM 0 0")
        t.join(2.0)
        self.assertFalse(t.is_alive())
        self.assertEqual(quiet_calls, 1)
        self.assertIn("STOP", e.sent)

    def test_batched_pp_triggers_byield_and_keeps_existing_slot_state(self):
        e = _make_batched_engine(2)
        e.slot_busy[1] = True
        prompt_a = list(range(1, 20001))
        prompt_b = list(range(1, 201))
        done_a, done_b = threading.Event(), threading.Event()

        ta = threading.Thread(
            target=lambda: (list(e.generate_batched(prompt_a, 4, {}, threading.Event())), done_a.set()),
            daemon=True,
        )
        ta.start()
        self.assertTrue(_wait_until(lambda: any(s.startswith("BGEN 0 ") for s in e.sent)))

        # Free slot 1 and queue shorter Request B while A streams PP lines (must wake immediately, not after 10s).
        e.slot_busy[1] = False
        tb = threading.Thread(
            target=lambda: (list(e.generate_batched(prompt_b, 4, {}, threading.Event())), done_b.set()),
            daemon=True,
        )
        tb.start()
        self.assertTrue(_wait_until(lambda: e.waiting >= 1))
        t0 = time.monotonic()
        e.lines.put("PP 4096 20000 500 8192.0")
        self.assertTrue(_wait_until(lambda: "BYIELD 0" in e.sent, timeout=1.0))
        self.assertLess(time.monotonic() - t0, 1.0)

        # A yields into slot 0: existing slot_busy and slot_live state semantics are unchanged.
        e.lines.put("YIELDED 0 4096")
        e.lines.put("DONE 0 20000 500.0 0.0 cancel 0 0 0")
        e.lines.put("BADM 0 0")
        self.assertTrue(_wait_until(lambda: any(s.startswith("BGEN 1 ") for s in e.sent)))

        self.assertTrue(e.slot_busy[0])
        view0 = e.slots_view()[0]
        self.assertEqual(view0["state"], "reading")
        self.assertEqual(view0["prompt_read"], 4096)

        # Finish B -> A resumes on slot 0 and completes cleanly.
        e.lines.put("T 7")
        e.lines.put("DONE 1 200 10.0 2.0 stop 0 0 0")
        e.lines.put("BADM 1 0")
        self.assertTrue(done_b.wait(2.0))
        self.assertTrue(_wait_until(lambda: sum(s.startswith("BGEN 0 ") for s in e.sent) == 2))

        e.lines.put("T 8")
        e.lines.put("DONE 1 20000 900.0 4.0 stop 0 0 4096")
        e.lines.put("BADM 0 0")
        self.assertTrue(done_a.wait(2.0))
        ta.join(2.0)
        tb.join(2.0)

    def test_solo_pp_triggers_give_way_immediately(self):
        e = _make_batched_engine(2)
        e._may_go_solo = lambda left, solo_again, embeddings: True
        prompt_a = list(range(1, 20001))
        prompt_b = list(range(1, 201))
        done_a, done_b = threading.Event(), threading.Event()

        ta = threading.Thread(
            target=lambda: (list(e.generate_batched(prompt_a, 4, {}, threading.Event())), done_a.set()),
            daemon=True,
        )
        ta.start()
        self.assertTrue(_wait_until(lambda: any(s.startswith("GEN ") for s in e.sent)))

        tb = threading.Thread(
            target=lambda: (list(e.generate_batched(prompt_b, 4, {}, threading.Event())), done_b.set()),
            daemon=True,
        )
        tb.start()
        self.assertTrue(_wait_until(lambda: e.waiting >= 1))
        t0 = time.monotonic()
        e.lines.put("PP 2048 20000 250 8192.0")
        self.assertTrue(_wait_until(lambda: any(s.startswith("BYIELD ") for s in e.sent), timeout=1.0))
        self.assertLess(time.monotonic() - t0, 1.0)

        yielded_slot = int([s for s in e.sent if s.startswith("BYIELD ")][0].split()[1])
        other_slot = 1 - yielded_slot
        e.lines.put(f"YIELDED {yielded_slot} 2048")
        e.lines.put("DONE 0 20000 250.0 0.0 cancel 0 0 0")
        self.assertTrue(_wait_until(lambda: any(s.startswith(f"BGEN {other_slot} ") for s in e.sent)))
        self.assertTrue(e.slot_busy[yielded_slot])

        e.lines.put("T 3")
        e.lines.put("DONE 1 200 10.0 2.0 stop 0 0 0")
        e.lines.put(f"BADM {other_slot} 0")
        self.assertTrue(done_b.wait(2.0))
        self.assertTrue(_wait_until(lambda: any(s.startswith(f"BGEN {yielded_slot} ") for s in e.sent)))

        e.lines.put("T 4")
        e.lines.put("DONE 1 20000 700.0 4.0 stop 0 0 2048")
        e.lines.put(f"BADM {yielded_slot} 0")
        self.assertTrue(done_a.wait(2.0))
        ta.join(2.0)
        tb.join(2.0)


if __name__ == "__main__":
    unittest.main()
