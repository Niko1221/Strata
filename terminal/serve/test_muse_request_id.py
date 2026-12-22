"""#10851: with an engine that repeats a request's id, no line written before it reaches the request."""
import queue
import threading
import types
import unittest

from serve import server as S


def engine(lines, info):
    e = S.StrataEngine.__new__(S.StrataEngine)
    e.info, e.lines, e._ctl_mode, e.gen, e.muse_engine = info, queue.Queue(), "solo", 1, True
    for x in lines:
        e.lines.put(x + "\n")
    return e


class RequestId(unittest.TestCase):
    def read(self, e):
        got = []
        for _ in e._control(threading.Event(), got.append):
            pass
        return got

    def test_leftovers_of_an_ended_request_are_skipped(self):
        e = engine(["ERR unknown command", "T 5", "T 6", "DONE 2 1 1 1 stop 0 0 0", "RID 1 -1", "T 7", "DONE 1 1 1 1 stop 0 0 0"], {"rid": 1})
        self.assertEqual(e._with_rid("GEN 9"), "GEN 9 rid=1")
        self.assertEqual(self.read(e), [7])

    def test_an_engine_without_ids_reads_as_before(self):
        e = engine(["T 7", "DONE 1 1 1 1 stop 0 0 0"], {})
        self.assertEqual(e._with_rid("GEN 9"), "GEN 9")
        self.assertEqual(self.read(e), [7])

    def test_only_an_engine_with_ids_is_asked_to_give_way(self):
        self.assertTrue(engine([], {"rid": 1})._supports_byield())
        self.assertFalse(engine([], {})._supports_byield())

    def test_a_new_request_in_a_slot_drops_what_waited_there(self):
        e = engine([], {"rid": 1})
        e.slot_q, e.slot_busy, e.ended = [queue.Queue()], [True], False
        e.slot_q[0].put("BT 0 5\n")
        e.proc = types.SimpleNamespace(stdout=iter(["RID 4 0\n", "BT 0 6\n"]), poll=lambda: 0)
        e._pump()
        self.assertEqual(e.slot_q[0].get_nowait(), "BT 0 6\n")


if __name__ == "__main__":
    unittest.main()
