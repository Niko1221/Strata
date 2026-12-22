"""First admission across busy-slot retries, against the protocol engine from test_parallel."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from serve import server, test_parallel as tp


class AdmissionRetry(tp.FakeEngineCase):
    def setUp(self):
        self.start(2)
        e = self.engine
        with e.slot_cv:
            e.slot_busy[:] = [True, True]
            e.slot_claims.update((0, 1))
        self.now = 100.0
        clock = mock.Mock(wraps=time)
        clock.monotonic = lambda: self.now
        patches = mock.patch.multiple(server, time=clock, ADMIT_SHORT_FIRST=32, ADMIT_MAX_WAIT_S=30.0)
        patches.start()
        self.addCleanup(patches.stop)

    def release(self):
        e = self.engine
        with e.slot_cv:
            e.slot_busy[0] = False
            e.slot_claims.remove(0)
            e.slot_cv.notify_all()

    def check_clean(self):
        e = self.engine
        self.assertEqual((e.waiting, e.admitting, e.wait_lens), (0, 0, []))
        self.assertFalse(getattr(e, "_slot_waiters", None))
        self.assertEqual((e.slot_busy, e.slot_claims), ([False, True], {1}))
        self.assertFalse(e.ctl.locked())

    def race(self, first, second, wake_first, *, age=False):
        """One spurious wake, then free one slot. Let the wrong waiter run until it waits again or finishes."""
        e = self.engine
        wait = e.slot_cv.wait
        local = threading.local()
        ready = {first: threading.Event(), second: threading.Event()}
        retry = threading.Event()
        allowed = set()
        cancels = {n: threading.Event() for n in ready}

        def wake(n):
            with e.slot_cv:
                allowed.add(n)
                e.slot_cv.notify_all()

        def gated_wait(timeout=None):
            n = local.length
            if n in allowed:
                if all(e.slot_busy) and not retry.is_set():
                    allowed.remove(n)
                    retry.set()
                else:
                    wake(second if n == first else first)
                    return wait(timeout)
            ready[n].set()
            while n not in allowed:
                if not wait(5):
                    raise AssertionError("waiter did not get a turn")
            return True

        def run(n):
            local.length = n
            try:
                return [t for t in e.generate_batched([42] * n, 1, {}, cancels[n]) if t is not None]
            finally:
                wake(second if n == first else first)

        with mock.patch.object(e.slot_cv, "wait", gated_wait), ThreadPoolExecutor(2) as pool:
            try:
                a = pool.submit(run, first)
                self.assertTrue(ready[first].wait(5))
                self.now += 20
                wake(first)
                self.assertTrue(retry.wait(5))
                self.now += 1
                b = pool.submit(run, second)
                self.assertTrue(ready[second].wait(5))
                if age:
                    self.now += 10  # 31 s since arrival, only 11 s since the retry
                with e.slot_cv:
                    self.release()
                    wake(wake_first)
                self.assertEqual([len(a.result(5)), len(b.result(5))], [1, 1])
            finally:
                for n, cancel in cancels.items():
                    cancel.set()
                    wake(n)
        self.check_clean()
        return [int(line.split()[2]) for line in self.log.read_text().splitlines() if line.startswith("BGEN ")]

    def test_long_wakes_first_but_short_gets_the_slot(self):
        self.assertEqual(self.race(96, 8, 96), [8, 96])
        self.assertEqual(list(self.engine.arrivals), [100.0, 121.0])

    def test_age_from_first_arrival_survives_multiple_retries(self):
        self.assertEqual(self.race(96, 8, 8, age=True), [96, 8])
        self.assertEqual(list(self.engine.arrivals), [100.0, 121.0])

    def test_fifo_within_a_class(self):
        self.assertEqual(self.race(96, 64, 64), [96, 64])

    def test_disabled_allows_the_first_to_wake_through(self):
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 0):
            self.assertEqual(self.race(96, 8, 96), [96, 8])

    def test_coalesced_follower_can_finish_while_a_short_request_waits_for_its_slot(self):
        e = self.engine
        waiting = threading.Event()
        short, follower = threading.Event(), threading.Event()
        follower._strata_preslot = 0
        follower._strata_co = True
        wait = e.slot_cv.wait

        def signal(timeout=None):
            waiting.set()
            return wait(timeout)

        def run(n, cancel):
            return sum(t is not None for t in e.generate_batched([42] * n, 1, {}, cancel))

        with mock.patch.object(e.slot_cv, "wait", signal), ThreadPoolExecutor(2) as pool:
            try:
                a = pool.submit(run, 8, short)
                self.assertTrue(waiting.wait(5))
                b = pool.submit(run, 96, follower)
                self.assertEqual((b.result(5), a.result(5)), (1, 1))
            finally:
                short.set()
                follower.set()
                with e.slot_cv:
                    e.slot_cv.notify_all()
        self.assertIsNone(follower._strata_preslot)
        self.check_clean()

    def test_cancel_or_expire_during_slot_wait(self):
        e = self.engine
        for expired in (False, True):
            with self.subTest(expired=expired):
                cancel = threading.Event()
                cancel._strata_queue_deadline = self.now + 1

                def leave(timeout=None):
                    if expired:
                        self.now += 2
                    else:
                        cancel.set()

                with mock.patch.object(e.slot_cv, "wait", leave):
                    request = e.generate_batched([42] * 8, 1, {}, cancel)
                    if expired:
                        with self.assertRaises(server.QueueWaitExpired):
                            list(request)
                    else:
                        self.assertEqual(list(request), [])
                self.assertEqual((e.waiting, e.admitting, e.wait_lens), (0, 0, []))
                self.assertFalse(e.ctl.locked())
        self.release()
        tokens = e.generate_batched([42] * 96, 1, {}, threading.Event())
        self.assertEqual(sum(t is not None for t in tokens), 1)
        self.check_clean()
