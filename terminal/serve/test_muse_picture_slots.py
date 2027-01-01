"""A Glimmer picture request runs only when every slot is free. It must not wait for the slot of a read that gave way while it keeps
that read from going on.

    python -m unittest serve.test_muse_picture_slots -v
"""
import threading
import time
import unittest
from unittest import mock

from serve import test_parallel as tp
from serve.test_admit_order import engine_without_process

PICTURE = {"strata_hy4_images": ["/picture.png"]}


class PictureWithSlots(tp.FakeEngineCase):
    def test_a_picture_request_beside_a_read_that_gave_way(self):
        self.start(3)
        e, done, before = self.engine, {}, len(self.log.read_text().splitlines())
        e.muse_engine = True

        with mock.patch.object(e, "_supports_byield", lambda: True):
            threads = []
            for name, text, sampling in (("long", "long " * 700, {}), ("short", "a short one", {}), ("picture 1", "what is this", PICTURE),
                                         ("picture 2", "and what is this", PICTURE), ("long 2", "more " * 500, {})):
                cancel = threading.Event()
                threads.append(threading.Thread(target=lambda n=name, x=text, s=sampling, c=cancel: done.__setitem__(
                    n, sum(t is not None for t in e.generate_batched(list(x.encode()), 6, s, c))), daemon=True))
                threads[-1].cancel = cancel
                threads[-1].start()
                time.sleep(0.1)
            end = time.monotonic() + 40
            [t.join(max(0, end - time.monotonic())) for t in threads]
            hanging = [t for t in threads if t.is_alive()]
            [t.cancel.set() for t in hanging]
        log = [x.split()[0] for x in self.log.read_text().splitlines()[before:]]
        self.assertEqual(len(hanging), 0, (done, log))
        self.assertEqual(sorted(done), ["long", "long 2", "picture 1", "picture 2", "short"])
        self.assertTrue(all(done.values()), done)
        self.assertIn("YIELD", log)                         # the long read did give way
        self.assertFalse(any(e.slot_busy))
        self.assertEqual(e._image_draining, 0)
        self.assertTrue(e.ctl.acquire(timeout=1))
        e.ctl.release()


class GiveWay(unittest.TestCase):
    def test_a_read_does_not_give_way_to_a_picture_request(self):
        e, request = engine_without_process(3), threading.Event()
        e.wait_lens[:] = [[100, 0.0, True, None, request, False]]
        self.assertTrue(e._shorter_waiting(3000))
        request._strata_exclusive_image = True
        self.assertFalse(e._shorter_waiting(3000))


if __name__ == "__main__":
    unittest.main()
