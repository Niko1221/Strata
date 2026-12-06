"""SplitEngine.session_file delegation (save from cur, restore into decode).

Duck-typed members: only alive() and session_file() are touched, so no engine
process is started.  Run: python -m unittest terminal.serve.test_split_session_file
"""
import unittest

from serve.split import SplitEngine


class FakeEngine:
    def __init__(self, name):
        self.name = name
        self.calls = []
        self.alive_flag = True

    def alive(self):
        return self.alive_flag

    def session_file(self, action, path):
        self.calls.append((action, path))
        return {"tokens": 7, "bytes": 11, "ms": 1.0, "engine": self.name}


class TestSplitSessionFile(unittest.TestCase):
    def make(self):
        p, d = FakeEngine("prefill"), FakeEngine("decode")
        e = SplitEngine(p, d)
        return e, p, d

    def test_save_delegates_to_cur(self):
        e, p, d = self.make()
        e.__dict__["cur"] = p
        r = e.session_file("save", "x.session")
        self.assertEqual(p.calls, [("save", "x.session")])
        self.assertEqual(d.calls, [])
        self.assertEqual(r["engine"], "prefill")

    def test_save_falls_back_to_decode_when_cur_dead(self):
        e, p, d = self.make()
        e.__dict__["cur"] = p
        p.alive_flag = False
        r = e.session_file("save", "x.session")
        self.assertEqual(d.calls, [("save", "x.session")])
        self.assertEqual(r["engine"], "decode")

    def test_restore_goes_to_decode_and_becomes_cur(self):
        e, p, d = self.make()
        e.__dict__["cur"] = p
        e.__dict__["held"] = [1, 2, 3]
        r = e.session_file("restore", "x.session")
        self.assertEqual(d.calls, [("restore", "x.session")])
        self.assertEqual(p.calls, [])
        self.assertIs(e.__dict__["cur"], d)
        self.assertEqual(e.__dict__["held"], [])
        self.assertEqual(r["engine"], "decode")

    def test_hasattr_gate_passes(self):
        e, _, _ = self.make()
        self.assertTrue(hasattr(e, "session_file"))


if __name__ == "__main__":
    unittest.main()
