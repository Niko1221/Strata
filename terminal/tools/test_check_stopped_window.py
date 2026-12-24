import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_stopped_window as C


def fake(after_stop=b"same", repeats=True, stops=True):
    """An engine that counts upwards.  After a STOP the next request's logits are `after_stop`."""
    state = {"stopped": False, "n": 0}

    def gen(ids, n, stop=0, pause=0.0):
        logits = after_stop if state["stopped"] else b"same"
        state["n"] += 1
        state["stopped"] = bool(stop) and stops
        return list(range(min(n, stop + 2) if stop else n)), logits if repeats else str(state["n"]).encode(), state["stopped"]

    return gen


class StoppedWindowGate(unittest.TestCase):
    def test_same_logits_pass(self):
        self.assertEqual(C.check(fake(), [1, 2], 5), (5, 0))

    def test_other_logits_after_a_stop_fail(self):
        self.assertEqual(C.check(fake(after_stop=b"other"), [1, 2], 5), (5, 5))

    def test_a_reference_that_does_not_repeat_is_not_judged(self):
        self.assertEqual(C.check(fake(repeats=False), [1, 2], 5), (0, 0))

    def test_a_reply_that_ended_by_itself_is_not_judged(self):
        self.assertEqual(C.check(fake(stops=False), [1, 2], 5), (0, 0))


if __name__ == "__main__":
    unittest.main()
