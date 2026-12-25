"""Concurrent prompt encoding must be serialized and visible to burst admission."""
import threading
import time
import types
import unittest

from serve.server import Service


class EncodeSerialization(unittest.TestCase):
    def test_encodes_are_serialized_and_pending_is_published_on_engine(self):
        svc = Service.__new__(Service)
        svc._encode_lock = threading.Lock()
        svc.engine = types.SimpleNamespace(_encode_pending=0)
        guard = threading.Lock()
        state = {"active": 0, "max_active": 0, "max_pending": 0, "seen": 0}

        def locked(messages, tools, kwargs, store=True):
            with guard:
                state["active"] += 1
                state["seen"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
                state["max_pending"] = max(state["max_pending"], svc.engine._encode_pending)
            time.sleep(0.05)
            with guard:
                state["active"] -= 1
            return [len(messages)], False

        svc._encode_prompt_locked = locked
        barrier = threading.Barrier(4)
        errors = []

        def run(i):
            try:
                barrier.wait()
                self.assertEqual(svc.encode_prompt([{"role": "user", "content": str(i)}], [], {}), [1])
            except Exception as exc:  # noqa: BLE001 - surfaced by the main thread
                errors.append(exc)

        threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(state["seen"], 4)
        self.assertEqual(state["max_active"], 1)
        self.assertGreaterEqual(state["max_pending"], 2)
        self.assertEqual(svc.engine._encode_pending, 0)


if __name__ == "__main__":
    unittest.main()
