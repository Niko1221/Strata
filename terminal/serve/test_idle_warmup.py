"""Regression tests for Z1 idle speculative warmup (serve/server.py)."""

from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace

from serve.server import Service


class _FakeEngine:
    def __init__(self, gen: int = 1):
        self.gen = gen
        self.calls: list[tuple[list[int], int, dict]] = []

    def generate(self, prompt_ids, max_new, sampling, cancel):
        self.calls.append((list(prompt_ids), max_new, dict(sampling)))
        yield 1
        yield 2


def _make_service(gen: int = 1) -> tuple[Service, _FakeEngine]:
    svc = object.__new__(Service)
    eng = _FakeEngine(gen=gen)
    svc.engine = eng
    svc.idle_warmup_enabled = True
    svc.idle_warmup_s = 2.0
    svc.last_request_at = 100.0
    svc.status_lock = threading.Lock()
    svc.status = {"busy": False, "queued": 0}
    svc.fifo = threading.Lock()
    svc._last_warmup_prompt = None
    svc._last_warmup_gen = None
    svc._last_warmed_len = None
    svc._warmup_cancel = None
    svc.loaded = lambda: True
    return svc, eng


class IdleWarmupTests(unittest.TestCase):
    def test_multimodal_prompt_clears_warmup_and_skips_idle_run(self):
        svc, eng = _make_service(gen=1)
        text_prompt = list(range(100, 140))
        mm_prompt = list(range(100, 160))

        # Earlier text-only prompt remembered (e.g. before engine reload).
        svc.record_warmup_prompt(text_prompt)
        self.assertEqual(svc._last_warmup_prompt, text_prompt)

        # A multimodal turn must clear any remembered prompt so idle warmup
        # never replays text-only placeholder IDs over cached vision embeddings.
        svc.record_warmup_prompt(mm_prompt, has_images=True, already_warm_gen=1)
        self.assertIsNone(svc._last_warmup_prompt)
        self.assertEqual(svc._run_idle_warmup_once(now=110.0), "nothing")
        self.assertEqual(eng.calls, [])

    def test_same_generation_already_warm_does_not_overwrite_reply_kv(self):
        svc, eng = _make_service(gen=3)
        prompt = list(range(1, 50))

        # Live request running on engine gen=3 marks that generation warm.
        svc.record_warmup_prompt(prompt, has_images=False, already_warm_gen=3)
        self.assertEqual(svc._run_idle_warmup_once(now=110.0), "already_warm")
        self.assertEqual(eng.calls, [])

        # After an engine reload (gen advances to 4), idle warmup fires as designed.
        eng.gen = 4
        self.assertEqual(svc._run_idle_warmup_once(now=110.0), "warmed")
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(eng.calls[0][0], prompt)
        self.assertEqual(eng.calls[0][1], 4)

        # Second idle tick on gen=4 is a no-op.
        self.assertEqual(svc._run_idle_warmup_once(now=120.0), "already_warm")
        self.assertEqual(len(eng.calls), 1)

    def test_legacy_record_warmup_prompt_without_gen_still_warms(self):
        svc, eng = _make_service(gen=1)
        prompt = list(range(10, 40))

        svc.record_warmup_prompt(prompt)
        self.assertEqual(svc._run_idle_warmup_once(now=110.0), "warmed")
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(svc._run_idle_warmup_once(now=120.0), "already_warm")

    def test_mid_prefill_cancel_still_warms_but_first_token_marks_warm(self):
        svc, eng = _make_service(gen=5)
        prompt_canceled = list(range(1, 60))
        prompt_finished = list(range(1, 80))

        # Request starts (text-only) and client cancels before first token arrives:
        # prompt is recorded without marking gen=5 warm, so idle warmup can finish reading it.
        svc.record_warmup_prompt(prompt_canceled, has_images=False)
        self.assertEqual(svc._run_idle_warmup_once(now=110.0), "warmed")
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(eng.calls[0][0], prompt_canceled)

        # Next turn reaches first token: mark_warmup_prompt_warm suppresses redundant idle rerun on gen=5.
        svc.record_warmup_prompt(prompt_finished, has_images=False)
        svc.mark_warmup_prompt_warm(prompt_finished, gen=5)
        self.assertEqual(svc._run_idle_warmup_once(now=120.0), "already_warm")
        self.assertEqual(len(eng.calls), 1)

        # Engine reload advances gen to 6 -> idle warmup fires once for the remembered prompt.
        eng.gen = 6
        self.assertEqual(svc._run_idle_warmup_once(now=130.0), "warmed")
        self.assertEqual(len(eng.calls), 2)
        self.assertEqual(eng.calls[1][0], prompt_finished)

    def test_short_prompt_clears_stale_remembered_prompt(self):
        svc, eng = _make_service(gen=2)
        prompt_a = list(range(100, 132))   # 32 IDs
        prompt_b15 = list(range(200, 215)) # 15 IDs (< 16)
        prompt_b16 = list(range(200, 216)) # 16 IDs (exact threshold)

        # A is recorded and canceled before its first token; then short B (15 IDs) runs and reaches first token.
        svc.record_warmup_prompt(prompt_a, has_images=False)
        svc.record_warmup_prompt(prompt_b15, has_images=False)
        svc.mark_warmup_prompt_warm(prompt_b15, gen=2)
        self.assertIsNone(svc._last_warmup_prompt)
        self.assertEqual(svc._run_idle_warmup_once(now=110.0), "nothing")
        self.assertEqual(eng.calls, [])

        # At exactly 16 IDs, B is recorded and marked warm on first token.
        svc.record_warmup_prompt(prompt_b16, has_images=False)
        svc.mark_warmup_prompt_warm(prompt_b16, gen=2)
        self.assertEqual(svc._run_idle_warmup_once(now=120.0), "already_warm")

        # Empty / None prompt also clears remembered state cleanly.
        svc.record_warmup_prompt([], has_images=False)
        self.assertIsNone(svc._last_warmup_prompt)
        self.assertEqual(svc._run_idle_warmup_once(now=130.0), "nothing")

    def test_same_length_different_prompt_invalidates_warm_marker(self):
        svc, eng = _make_service(gen=2)
        prompt_a = list(range(100, 132))  # 32 IDs
        prompt_b = list(range(300, 332))  # different 32 IDs (same length)

        # Complete A on gen=2 -> marked warm.
        svc.record_warmup_prompt(prompt_a, has_images=False)
        svc.mark_warmup_prompt_warm(prompt_a, gen=2)
        self.assertEqual(svc._run_idle_warmup_once(now=110.0), "already_warm")

        # Re-recording the exact same A on the same gen keeps it warm (no redundant rerun).
        svc.record_warmup_prompt(prompt_a, has_images=False)
        self.assertEqual(svc._run_idle_warmup_once(now=115.0), "already_warm")

        # Record different B of the same length and cancel before its first token -> warm marker invalidated.
        svc.record_warmup_prompt(prompt_b, has_images=False)
        self.assertEqual(svc._run_idle_warmup_once(now=120.0), "warmed")
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(eng.calls[0][0], prompt_b)
        self.assertEqual(svc._run_idle_warmup_once(now=130.0), "already_warm")

    def test_parallel_out_of_order_mark_warm_does_not_mark_newer_same_length_prompt(self):
        svc, eng = _make_service(gen=2)
        prompt_a = list(range(100, 132))  # 32 IDs
        prompt_b = list(range(400, 432))  # different 32 IDs (same length)

        # A starts, then B starts concurrently and cancels before first token; A reaches first token afterward.
        svc.record_warmup_prompt(prompt_a, has_images=False)
        svc.record_warmup_prompt(prompt_b, has_images=False)
        svc.mark_warmup_prompt_warm(prompt_a, gen=2)

        # A's first token must NOT mark B warm.
        self.assertEqual(svc._run_idle_warmup_once(now=110.0), "warmed")
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(eng.calls[0][0], prompt_b)
        self.assertEqual(svc._run_idle_warmup_once(now=120.0), "already_warm")

    def test_mid_warmup_prompt_replacement_is_not_falsely_marked_warm(self):
        svc, eng = _make_service(gen=3)
        prompt_a = list(range(100, 132))  # 32 IDs
        prompt_b = list(range(500, 532))  # different 32 IDs

        orig_generate = eng.generate

        def generate_with_interleaved_record(prompt_ids, max_new, sampling, cancel):
            for tok in orig_generate(prompt_ids, max_new, sampling, cancel):
                yield tok
            # Simulate a newer same-length prompt B being recorded just before warmup finishes.
            if prompt_ids == prompt_a:
                svc.record_warmup_prompt(prompt_b, has_images=False)

        eng.generate = generate_with_interleaved_record
        svc.record_warmup_prompt(prompt_a, has_images=False)
        self.assertEqual(svc._run_idle_warmup_once(now=110.0), "warmed")
        # B must NOT have been marked warm by A's warmup finishing -> next idle tick warms B once.
        self.assertEqual(svc._run_idle_warmup_once(now=120.0), "warmed")
        self.assertEqual(len(eng.calls), 2)
        self.assertEqual(eng.calls[1][0], prompt_b)
        self.assertEqual(svc._run_idle_warmup_once(now=130.0), "already_warm")

    def test_multimodal_between_identical_text_prompts_clears_warm_state(self):
        svc, eng = _make_service(gen=4)
        prompt_a = list(range(100, 132))
        prompt_mm = list(range(100, 150))

        # Complete A on gen=4 -> warm.
        svc.record_warmup_prompt(prompt_a, has_images=False)
        svc.mark_warmup_prompt_warm(prompt_a, gen=4)
        self.assertEqual(svc._run_idle_warmup_once(now=110.0), "already_warm")

        # Multimodal turn runs and clears remembered prompt + warm marker.
        svc.record_warmup_prompt(prompt_mm, has_images=True)
        self.assertEqual(svc._run_idle_warmup_once(now=120.0), "nothing")

        # Later, same A is sent and canceled mid-prefill -> KV was replaced by multimodal, so A warms once.
        svc.record_warmup_prompt(prompt_a, has_images=False)
        self.assertEqual(svc._run_idle_warmup_once(now=130.0), "warmed")
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(eng.calls[0][0], prompt_a)

    def _run_with_pre_acquire_hook(self, svc: Service, hook, *, now: float = 110.0) -> str:
        """Pause the idle thread just before `self.fifo.acquire(blocking=False)` and run `hook()`."""
        real_fifo = svc.fifo

        class _HookedFifo:
            def __init__(self):
                self.fired = False

            def acquire(self, blocking=True):
                if not self.fired:
                    self.fired = True
                    hook()
                return real_fifo.acquire(blocking=blocking)

            def release(self):
                return real_fifo.release()

        svc.fifo = _HookedFifo()
        try:
            return svc._run_idle_warmup_once(now=now)
        finally:
            svc.fifo = real_fifo

    def test_pre_acquire_handoff_multimodal_short_and_replacement_never_send_stale(self):
        prompt_a = list(range(100, 132))   # 32 IDs
        prompt_b = list(range(600, 632))   # different 32 IDs
        prompt_short = list(range(700, 715))  # 15 IDs (< 16)

        # 1. Multimodal request intervenes before fifo.acquire -> zero stale engine calls.
        svc, eng = _make_service(gen=1)
        svc.record_warmup_prompt(prompt_a, has_images=False)
        res = self._run_with_pre_acquire_hook(
            svc, lambda: (svc._cancel_idle_warmup(), svc.record_warmup_prompt(prompt_b, has_images=True))
        )
        self.assertEqual(res, "nothing")
        self.assertEqual(eng.calls, [])

        # 2. Short (<16) request intervenes before fifo.acquire -> zero stale engine calls.
        svc, eng = _make_service(gen=1)
        svc.record_warmup_prompt(prompt_a, has_images=False)
        res = self._run_with_pre_acquire_hook(
            svc, lambda: (svc._cancel_idle_warmup(), svc.record_warmup_prompt(prompt_short, has_images=False))
        )
        self.assertEqual(res, "nothing")
        self.assertEqual(eng.calls, [])

        # 3. Replacement text prompt B intervenes before fifo.acquire -> zero stale A calls,
        #    and the next idle step warms B once cleanly.
        svc, eng = _make_service(gen=1)
        svc.record_warmup_prompt(prompt_a, has_images=False)
        res = self._run_with_pre_acquire_hook(
            svc, lambda: (svc._cancel_idle_warmup(), svc.record_warmup_prompt(prompt_b, has_images=False))
        )
        self.assertEqual(res, "cancelled")
        self.assertEqual(eng.calls, [])
        self.assertEqual(svc._run_idle_warmup_once(now=120.0), "warmed")
        self.assertEqual(len(eng.calls), 1)
        self.assertEqual(eng.calls[0][0], prompt_b)

    def test_pre_acquire_handoff_warmed_or_reloaded_skips_stale_generate(self):
        prompt_a = list(range(100, 132))

        # 1. Same prompt A finishes and gets marked warm before fifo.acquire -> already_warm, 0 calls.
        svc, eng = _make_service(gen=2)
        svc.record_warmup_prompt(prompt_a, has_images=False)
        res = self._run_with_pre_acquire_hook(
            svc, lambda: svc.mark_warmup_prompt_warm(prompt_a, gen=2)
        )
        self.assertEqual(res, "already_warm")
        self.assertEqual(eng.calls, [])

        # 2. Engine reloads (gen changes) before fifo.acquire -> cancelled on old gen, warms on next tick.
        svc, eng = _make_service(gen=2)
        svc.record_warmup_prompt(prompt_a, has_images=False)
        res = self._run_with_pre_acquire_hook(svc, lambda: setattr(eng, "gen", 3))
        self.assertEqual(res, "cancelled")
        self.assertEqual(eng.calls, [])
        self.assertEqual(svc._run_idle_warmup_once(now=120.0), "warmed")
        self.assertEqual(len(eng.calls), 1)


if __name__ == "__main__":
    unittest.main()
