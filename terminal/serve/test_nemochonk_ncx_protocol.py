"""ncx (nc-cuda's runtime for our .strata packs: engine/src/nemochonk/ncx/ncx_serve.inc) speaks serve's line protocol with an INFO line that has no `tier=` / `kv=` / expert tier counts and a DONE line of 11 fields
(`DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_acc> <mtp_drafted> <reused> <expert_hits> <expert_lookups>`).  serve's reader and NemoChonk's stats view take both as they are."""

from __future__ import annotations

import sys
import queue
import time
import threading
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import nemochonk_kind
from serve import server, test_parallel
from serve.test_parallel import FakeEngineCase

NCX_INFO = ("INFO engine=ncx-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=44 vocab=262144 chunk=512 vram_experts=9120/14336 expert_slots=9120 experts=14336 "
            "expert_cache_mib=26000 mtp=0 images=0 prefix_cache=1")
NCX_DONE = "DONE 37 812 143.50 512.25 stop 0 0 700 8123 9456"


class Requests(FakeEngineCase):
    def test_eos_consumes_bdone_even_when_the_client_closes_at_the_token(self):
        with mock.patch.object(test_parallel, "FAKE_BATCH", test_parallel.FAKE_BATCH.replace("257", "2")):
            self.start(2)
        self.engine.nemochonk_engine = True

        class Tokenizer(test_parallel.ByteTokenizer):
            def encode(self, text, parse_special=False, plain=()):
                if parse_special and text == "</s>":
                    return [2]
                return super().encode(text, parse_special, plain)

        server.Service(self.engine, Tokenizer(), self.svc.template)
        with mock.patch.object(self.engine, "_send", wraps=self.engine._send) as send:
            stream = self.engine.generate(list(b"hello"), 64, {}, threading.Event())
            for token in stream:
                if token == 2:
                    stream.close()
                    break
            self.assertEqual(token, 2)
            self.assertGreater(self.engine.last["decode_ms"], 0)
            self.assertFalse(any(c.args[0].startswith("BSTOP") for c in send.call_args_list))

    def test_one_token_reply_keeps_the_forwarded_prompt(self):
        self.start(2)
        self.engine.nemochonk_engine = True
        prompt = list(b"abc" * 200)
        for close in (True, False):
            stream = self.engine.generate(prompt, 1, {}, threading.Event())
            token = next(t for t in stream if t is not None)
            if close:
                stream.close()
            else:
                list(stream)
            self.assertEqual(self.engine.slot_held[0], prompt)
            prompt = prompt + [token, 98]
        self.assertEqual([line.split()[1] for line in self.log.read_text().splitlines()], ["0", "0"])

    def test_turn_checkpoint_routes_history_without_empty_thinking_markers(self):
        fake = test_parallel.FAKE_BATCH.replace('BADM {slot} {1 if cont else 0}', 'BADM {slot} {1 if cont else 0} turn=16')
        with mock.patch.object(test_parallel, "FAKE_BATCH", fake):
            self.start(2)
        self.engine.nemochonk_engine = True
        first = list(b"abcdefghijklmnop")
        chat = first + [34, 35]
        answer = [t for t in self.engine.generate(chat, 2, {}, threading.Event()) if t is not None]
        follow = first + answer + [2, 3, 81, 4, 34, 35]
        for prompt in (follow, [99] + follow[1:]):
            list(self.engine.generate(prompt, 1, {}, threading.Event()))
        self.assertEqual([line.split()[1] for line in self.log.read_text().splitlines()], ["0", "0", "1"])

    def test_advertised_byield_allows_shorter_admission(self):
        self.start(2)
        self.engine.nemochonk_engine = True
        self.engine.info["byield"] = "1"
        replies = self.race("long " * 600, "short")
        self.assertEqual([item[0] for item in replies.values()], ["ok, done."] * 2)
        rows = self.log.read_text().splitlines()
        self.assertEqual([r.split()[1] for r in rows if r.startswith("BGEN")], ["0", "1", "0"])

    def _admit_during_read(self, at, waiting):
        e = self.engine
        e.nemochonk_engine = True
        e.info["byield"] = "1"
        reached = threading.Event()

        def long_read():
            for token in e.generate([70] * 2048, 1, {}, threading.Event()):
                if token is None and e.progress and e.progress[0] >= at:
                    reached.set()

        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(long_read)
            self.assertTrue(reached.wait(5))
            list(e.generate(waiting, 1, {}, threading.Event()))
            first.result(timeout=5)
        return [r.split()[1] for r in self.log.read_text().splitlines() if r.startswith("BGEN")]

    def test_yield_counts_only_the_new_turn_on_a_free_slot(self):
        self.start(2)
        history = [73] * 1500
        self.engine.slot_held[1] = history + [34, 35]
        self.engine.slot_turn[1] = len(history)
        self.assertEqual(self._admit_during_read(256, history + [81] * 26), ["0", "1", "0"])

    def test_no_yield_for_a_cold_prompt_larger_than_the_unread_tail(self):
        self.start(2)
        self.assertEqual(self._admit_during_read(1536, [76] * 768), ["0", "1"])

    @mock.patch.object(server, "ADMIT_SHORT_FIRST", 0)
    def test_yield_passes_control_to_the_request_that_can_use_it(self):
        self.start(3)
        e = self.engine
        e.nemochonk_engine = True
        e.info["byield"] = 1
        # The older 768-token waiter is already blocked on ctl when the
        # 32-token request arrives. It must not take the latter's turn.
        lock = e.ctl
        older = threading.Event()
        active = threading.Event()
        local = threading.local()

        def acquire(**kwargs):
            if local.n == 768:
                older.set()
            return lock.acquire(**kwargs)

        def run(n):
            local.n = n
            for _ in e.generate([n // 32] * n, 1, {}, threading.Event()):
                if n == 1024:
                    active.set()

        with mock.patch.object(e, "ctl", wraps=lock) as ctl, ThreadPoolExecutor(3) as pool:
            ctl.acquire.side_effect = acquire
            long = pool.submit(run, 1024)
            self.assertTrue(active.wait(3))
            medium = pool.submit(run, 768)
            self.assertTrue(older.wait(3))
            short = pool.submit(run, 32)
            for job in (long, medium, short):
                job.result(timeout=6)
        reads = [int(r.split()[2]) for r in self.log.read_text().splitlines() if r.startswith("BGEN")]
        self.assertEqual(reads[:2], [1024, 32])

    def test_cancel_waiter_after_two_nested_yields(self):
        self.start(3)
        e = self.engine
        e.nemochonk_engine = True
        e.info["byield"] = 1
        lock = e.ctl
        local = threading.local()
        started = [threading.Event() for _ in range(3)]
        cancels = [threading.Event() for _ in range(3)]
        waiting, yielded = threading.Event(), threading.Event()

        def acquire(**kwargs):
            if local.i == 2:
                waiting.set()
                # The client leaves while blocked on admission.
                self.assertTrue(yielded.wait(4))
                return False
            return lock.acquire(**kwargs)

        def release():
            lock.release()
            if local.i == 0:
                # Deschedule the first reader immediately after unlocking,
                # until another reader owns ctl and has a waiter of its own.
                self.assertTrue(waiting.wait(4))
            elif local.i == 1:
                cancels[2].set()
                yielded.set()

        def run(i, n):
            local.i = i
            result = []
            for token in e.generate([71 + i] * n, 1, {}, cancels[i]):
                started[i].set()
                if token is not None:
                    result.append(token)
            return result

        with mock.patch.object(e, "ctl", wraps=lock) as ctl, ThreadPoolExecutor(3) as pool:
            ctl.acquire.side_effect = acquire
            ctl.release.side_effect = release
            try:
                a = pool.submit(run, 0, 1536)
                self.assertTrue(started[0].wait(3))
                b = pool.submit(run, 1, 512)
                self.assertTrue(started[1].wait(3))
                c = pool.submit(run, 2, 32)
                self.assertEqual(c.result(timeout=4), [])
                self.assertEqual([a.result(timeout=4), b.result(timeout=4)], [[ord("o")]] * 2)
                self.assertGreaterEqual(self.log.read_text().count("YIELD "), 2)
                self.assertFalse(any(e.slot_busy))
            finally:
                for ev in cancels + [waiting, yielded]:
                    ev.set()
                with e.slot_cv:
                    e.slot_cv.notify_all()

    def test_decode_context_exhaustion_reports_failure_and_releases_the_slot(self):
        fake = test_parallel.FAKE_BATCH.replace("nonfinite{BDONE_MS}", "context_memory{BDONE_MS}")
        with mock.patch.object(test_parallel, "FAKE_BATCH", fake):
            self.start(2)
        e = self.engine
        e.nemochonk_engine = True
        with self.assertRaisesRegex(ValueError, "not enough GPU/system memory"):
            list(e.generate(list(b"NFSLOT"), 12, {}, threading.Event()))
        self.assertEqual(e.last["finish"], "context_memory")
        self.assertFalse(any(e.slot_busy) or any(e.slot_held))
        self.assertEqual([t for t in e.generate([83], 1, {}, threading.Event()) if t is not None], [ord("o")])

    def test_cancel_when_the_long_read_yields_releases_its_slot(self):
        self.start(2)
        engine = self.engine
        engine.nemochonk_engine = True
        engine.info["byield"] = 1
        cancel = threading.Event()
        started = threading.Event()
        parse = engine._parse_done

        def cancel_on_yield(line):
            if engine._yielded:
                cancel.set()
            parse(line)

        def read_long():
            for token in engine.generate(list(b"long " * 600), 4, {}, cancel):
                started.set()
                self.assertIsNone(token)

        with mock.patch.object(engine, "_parse_done", side_effect=cancel_on_yield), \
                mock.patch.object(engine, "_send", wraps=engine._send) as send, ThreadPoolExecutor(1) as pool:
            long = pool.submit(read_long)
            self.assertTrue(started.wait(5))
            short = list(engine.generate(list(b"short"), 2, {}, threading.Event()))
            long.result(timeout=5)
            self.assertEqual(bytes(x for x in short if x is not None), b"ok")
            self.assertTrue(cancel.is_set())
            self.assertIn(mock.call("BSTOP 0"), send.call_args_list)
            self.assertFalse(any(engine.slot_busy))
            self.assertIsNone(engine._yielded)

    def test_first_request_stays_in_its_slot_as_more_arrive(self):
        self.start(4)
        self.engine.nemochonk_engine = True
        self.assertFalse(self.engine._supports_byield())
        ready = threading.Barrier(4)

        def generate(i):
            stream = self.engine.generate(list(f"LONGREPLY {i}".encode()), 20, {}, threading.Event())
            ready.wait(timeout=5)
            return bytes(t for t in stream if t is not None)

        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(generate, range(4))), [(b"ok, " + b"la " * 6)[:20]] * 4)
        lines = [line.split() for line in self.log.read_text().splitlines()]
        self.assertEqual([row[0] for row in lines], ["BGEN"] * 4)
        self.assertEqual({row[1] for row in lines}, {"0", "1", "2", "3"})

    def test_fifth_http_request_waits_for_a_slot(self):
        self.start(4)
        self.engine.nemochonk_engine = True
        self.assertEqual(self.get("/v1/status")["concurrency"]["serving"], 4)
        ready = threading.Barrier(5)

        def chat(i):
            ready.wait(timeout=5)
            response = self.chat(f"LONGREPLY {i}", max_tokens=20 + i)
            return response["choices"][0]["message"]["content"]

        with ThreadPoolExecutor(max_workers=5) as pool:
            replies = list(pool.map(chat, range(5)))
        lines = [line.split() for line in self.log.read_text().splitlines()]
        self.assertEqual([row[0] for row in lines], ["BGEN"] * 5)
        self.assertEqual(len({row[1] for row in lines}), 4)
        self.assertEqual(max(int(row[3]) for row in lines), 3)
        self.assertEqual(replies, [("ok, " + "la " * 10)[:20 + i] for i in range(5)])

    def test_uncached_slot_does_not_attract_a_matching_request(self):
        self.start(2)
        e = self.engine
        e.nemochonk_engine = True
        e.info["prefix_cache"] = "0"
        for prompt in (list(b"no cache"), list(b"no cache + reply")):
            list(e.generate(prompt, 1, {}, threading.Event()))
        self.assertEqual([line.split()[1] for line in self.log.read_text().splitlines()], ["0", "1"])
        self.assertFalse(any(row["held_tokens"] for row in e.slots_view()))

    def test_pressure_eviction_changes_the_next_slot_pick(self):
        # After a normal completion, the next prompt grows another slot's KV.
        fake = test_parallel.FAKE_BATCH.replace('        f = line.split()\n        slot = int(f[1]) if',
            '        if "99,99" in line: print("BEVICT 0", flush=True)\n        f = line.split()\n        slot = int(f[1]) if')
        with mock.patch.object(test_parallel, "FAKE_BATCH", fake):
            self.start(3)
        e = self.engine
        e.nemochonk_engine = True
        history = [73] * 600
        list(e.generate(history + [34, 35], 1, {}, threading.Event()))
        e.slot_turn[0] = len(history)
        self.assertEqual(e.slots_view()[0]["held_tokens"], 602)
        list(e.generate([99, 99], 1, {}, threading.Event()))
        follow = history + [81] * 26
        self.assertEqual(e._waiting_work(len(follow), follow), len(follow))
        self.assertEqual(e.slots_view()[0]["held_tokens"], 0)
        list(e.generate(follow, 1, {}, threading.Event()))
        self.assertEqual([r.split()[1] for r in self.log.read_text().splitlines() if r.startswith("BGEN")], ["0", "1", "2"])

    def test_image_erases_previous_slot_zero_history(self):
        self.start(2)
        e = self.engine
        e.nemochonk_engine = True
        prompt = list(b"first conversation")
        list(e.generate(prompt, 1, {}, threading.Event()))
        self.assertEqual(e.slot_held[0], prompt)
        e.slot_turn[0] = 12
        list(e.generate([10], 2, {"strata_hy4_images": ["test.ppm"]}, threading.Event()))
        self.assertEqual((e.slot_held[0], e.slot_turn[0]), ([], 0))

    def test_image_drain_allows_parked_read_but_blocks_new_text(self):
        self.start(2)
        e = self.engine
        e.nemochonk_engine = True
        e._image_draining = 1
        cancel = threading.Event()
        cancel._strata_queue_deadline = time.monotonic() + 0.1
        try:
            with self.assertRaises(server.QueueWaitExpired):
                list(e.generate([42], 2, {}, cancel))
            self.assertFalse(any(e.slot_busy))
            with self.assertRaises(StopIteration) as done:
                next(e._take_control(threading.Event(), 400, after_epoch=e.ctl_epoch))
            self.assertTrue(done.exception.value)
            e.ctl.release()
        finally:
            e._image_draining = 0

    def test_decode_is_visible_before_giving_control_to_an_image(self):
        self.start(2)
        e = self.engine
        e.nemochonk_engine = True
        states = []
        ctl = e.ctl

        def handoff():
            states.extend(x["state"] for x in e.slot_live if x)
            ctl.release()

        with mock.patch.object(e, "ctl", wraps=ctl) as wrapped:
            wrapped.release.side_effect = handoff
            list(e.generate([42], 4, {}, threading.Event()))
        self.assertEqual(states, ["decoding"])

    def test_quarantine_stops_a_yielded_read_before_releasing_the_slot(self):
        self.start(2)
        e = self.engine
        e.nemochonk_engine = True
        e.slot_busy[0] = True
        lines = queue.Queue()
        for line in ("YIELDED 0 512", "DONE 0 800 1.0 0.0 yield 0 0 0 0 0", "BADM 0 0"):
            lines.put(line)
        with mock.patch.object(e, "_send", wraps=e._send) as sent:
            e._quarantine_control("BADM", e.gen, lines, 0, False)
            with e.slot_cv:
                self.assertTrue(e.slot_cv.wait_for(lambda: not e.slot_busy[0], timeout=3))
            sent.assert_called_once_with("BSTOP 0")

    def test_image_uses_exclusive_gen_and_next_text_can_batch(self):
        self.start(2)
        self.engine.nemochonk_engine = True
        for sampling in ({"strata_hy4_images": ["test.ppm"]}, {}):
            tokens = self.engine.generate(list(b"hello!"), 3, sampling, threading.Event())
            self.assertEqual(bytes(t for t in tokens if t is not None), b"ok,")
        self.assertEqual([line.split()[0] for line in self.log.read_text().splitlines()], ["GEN", "BGEN"])


class Launch(unittest.TestCase):
    def test_local_ncx_and_packaged_engine_use_the_same_protocol(self):
        for path in ("build/nemochonk/ncx", "ncx.exe", "strata-nemochonk"):
            self.assertTrue(nemochonk_kind.is_nemochonk_exe(path))
            self.assertTrue(nemochonk_kind.is_nemochonk({"exe": path}))
        self.assertFalse(nemochonk_kind.is_nemochonk_exe("ncx_vision_test"))

    def test_slot_precedence_and_raw_device_flags(self):
        model = ["--model", "Ultra.strata"]
        for cfg, value in (({}, "3"), ({"parallel": 2}, "2"),
                           ({"parallel": 2, "user_args": ["--batch", "4"]}, "4")):
            args = nemochonk_kind.engine_args({"args": model + ["--parallel", "3"], **cfg}, announce=False)
            self.assertNotIn("--batch", args)
            self.assertEqual(args.count("--parallel"), 1)
            self.assertEqual(args[args.index("--parallel") + 1], value)
        for flags in (["--gpus", "2"], ["--gpu-ids", "0,1"], ["--peer-pool"]):
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "one NVIDIA"):
                nemochonk_kind.engine_args({"parallel": 2, "args": model + flags}, announce=False)
        with self.assertRaisesRegex(ValueError, "between 1 and 4"):
            nemochonk_kind.engine_args({"args": model + ["--batch", "two"]}, announce=False)

    def test_parallel_parking_is_a_default_and_keeps_the_requested_budget(self):
        for budget in ("0", "512"):
            with self.subTest(budget=budget), mock.patch("builtins.print") as notice:
                cfg = {"args": ["--model", "Ultra.strata", "--conversation-cache-mib", budget], "parallel": 2}
                args = nemochonk_kind.engine_args(cfg, announce=True)
                self.assertEqual(args[args.index("--conversation-cache-mib") + 1], budget)
                self.assertIn("Conversation parking is off by default", notice.call_args.args[0])

    def test_parallel_keeps_one_growing_gpu_cache_per_slot(self):
        cfg = {"args": ["--model", "Ultra.strata", "--ctx", "262144"], "backend": "cuda"}
        # #12530 raised 10-12 GiB cards at 256K to keep full VRAM KV (0.28 threshold); 8 GiB still engages --kv-resident.
        with mock.patch.object(nemochonk_kind, "_card_gib", return_value=8.0):
            self.assertIn("--kv-resident", nemochonk_kind.engine_args(cfg, announce=False))
            self.assertNotIn("--kv-resident", nemochonk_kind.engine_args(dict(cfg, parallel=2), announce=False))
        for flags in (["--no-kv-grow"], ["--kv-resident", "16384"]):
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "growing GPU KV"):
                nemochonk_kind.engine_args(dict(cfg, parallel=2, user_args=flags), announce=False)

    def test_concurrent_vision_has_no_speculative_history_reserve(self):
        cfg = {"args": ["--model", "Ultra.strata"], "backend": "cuda",
               "nemochonk_vision": "Vision.strata", "nemochonk_vision_device": "gpu"}
        with mock.patch.object(nemochonk_kind, "_card_gib", return_value=48.0), \
                mock.patch.object(nemochonk_kind, "_has_linux_display", return_value=False), \
                mock.patch.object(nemochonk_kind, "_ram_now", return_value=(96, 85)):
            single = nemochonk_kind.engine_args(cfg, announce=False)
            batch = nemochonk_kind.engine_args(dict(cfg, parallel=3), announce=False)
        self.assertIn("--vision", batch)
        # Elastic vision borrows memory on demand even for a single request.
        self.assertIn("--vision", single)
        self.assertNotIn("--vram-gib", single)
        self.assertNotIn("--vram-gib", batch)

    def test_parallel_is_explicit_and_skips_the_drafter(self):
        cfg = {"args": ["--model", "Ultra.strata"], "backend": "cuda", "nemochonk_dmtp5": "DMTP5.strata"}

        def args(**kw):
            return nemochonk_kind.engine_args({**cfg, **kw}, announce=False)
        self.assertNotIn("--parallel", args())
        for n in (2, 3, 4):
            flags = args(parallel=n)
            self.assertEqual(flags[flags.index("--parallel") + 1], str(n))
            self.assertNotIn("--dmtp5", flags)
        self.assertIn("--dmtp5", args(parallel=1))
        for overrides in ({"backend": "hip"}, {"backend": "metal"}, {"gpu": [0, 1]}, {"args": ["--model", "other.gguf"]}):
            with self.assertRaises(ValueError):
                args(parallel=2, **overrides)
        for invalid in (0, 5, 1.5, True):
            with self.assertRaises(ValueError):
                args(parallel=invalid)


class Done(unittest.TestCase):
    def test_eleven_field_done(self):
        eng = object.__new__(server.StrataEngine)
        eng.last = {}
        server.StrataEngine._parse_done(eng, NCX_DONE)
        self.assertEqual((eng.last["generated"], eng.last["prompt_tokens"], eng.last["finish"]), (37, 812, "stop"))
        self.assertEqual((eng.last["drafts_accepted"], eng.last["drafts_offered"], eng.last["reused"]), (0, 0, 700))
        self.assertEqual((eng.last["hits"], eng.last["lookups"]), (8123, 9456))

    def test_eight_field_done_of_the_pr_engine_still_parses(self):
        eng = object.__new__(server.StrataEngine)
        eng.last = {}
        server.StrataEngine._parse_done(eng, "DONE 5 100 12.0 40.0 stopped 0 0 64")
        self.assertEqual((eng.last["finish"], eng.last["reused"]), ("cancel", 64))
        self.assertNotIn("hits", eng.last)

    def test_stopped_and_length(self):
        eng = object.__new__(server.StrataEngine)
        eng.last = {}
        server.StrataEngine._parse_done(eng, "DONE 0 12 3.00 0.00 length 0 0 0 0 0")
        self.assertEqual(eng.last["finish"], "length")


class Info(unittest.TestCase):
    def info(self, line):
        return dict(p.split("=", 1) for p in line.split()[1:] if "=" in p)

    def test_the_stats_view_takes_ncx_info_with_no_tier_keys(self):
        info = self.info(NCX_INFO)
        self.assertNotIn("tier", info)
        last = {"hits": 8123, "lookups": 9456, "generated": 37}
        view = nemochonk_kind.stats_view(info, last, None)
        self.assertEqual((view["experts"]["vram"], view["experts"]["total"]), (9120, 14336))
        self.assertEqual(view["images"], False)                                    # images=0: the pack's picture reader is not loaded
        self.assertFalse(view["drafting"]["on"])
        self.assertEqual(view["last_request"]["expert_hit_rate"], round(8123 / 9456, 3))

    def test_images_one_is_read_as_pictures_on(self):
        self.assertTrue(nemochonk_kind.stats_view(self.info(NCX_INFO.replace("images=0", "images=1")), None, None)["images"])

    def test_empty_info_never_raises(self):
        view = nemochonk_kind.stats_view({}, {}, {})
        self.assertIsNone(view["images"])


class ContextMemoryError(unittest.TestCase):
    """P08: ERR context_memory returns a clear ValueError without marking the engine dead."""

    def test_context_memory_err_message_and_engine_stays_alive(self):
        msg = server.StrataEngine._err_message("context_memory")
        self.assertIn("context cache", msg)
        self.assertIn("--ctx", msg)
        self.assertIn("extra", server.StrataEngine._err_message("context_memory extra"))
        self.assertEqual(server.StrataEngine._err_message("prompt too long"), "prompt too long")
        # _raise_if_fatal_gpu must NOT mark ended on ERR context_memory
        eng = object.__new__(server.StrataEngine)
        eng.ended = False
        eng.last_err = None
        server.StrataEngine._raise_if_fatal_gpu(eng, "ERR context_memory")
        self.assertFalse(eng.ended)
        self.assertIsNone(eng.last_err)


class HeadLoRATest(unittest.TestCase):
    def test_adapter_refusal_does_not_roll_back_the_engine(self):
        import subprocess
        from unittest.mock import patch

        # No log file: a bad adapter must be distinguishable from a crash even without stderr.
        def launch(_, cmd, **kwargs):
            return subprocess.Popen([sys.executable, "-c", script], **kwargs)

        with patch.object(server, "popen", launch), patch.object(server, "end_leftover_engines"):
            for reason, code in (("invalid adapter", 1), ("invalid flags", 2), ("", 2)):
                script = (f"print('ERR head_lora {reason}'); " if reason else "") + f"raise SystemExit({code})"
                with self.subTest(reason=reason), self.assertRaises(server.EngineDied) as raised:
                    server.StrataEngine("strata-nemochonk", ["--head-lora", "bad.gguf"])
                self.assertEqual(server._should_rollback_unproven_start(raised.exception), not reason)
                if reason:
                    self.assertIn(reason, str(raised.exception))

    def test_legacy_and_future_engines(self):
        engine = object.__new__(server.StrataEngine)
        req = {"lora": [{"id": 0, "scale": 1}]}
        engine.head_loras = server.head_lora.capacity(["stop"])
        self.assertEqual(engine._gen_keys(req), engine._gen_keys({}))
        engine.head_loras = server.head_lora.capacity(["stop", "head_loras=8"])
        self.assertIn("head_lora=1.0,", engine._gen_keys(req))
        for caps in (["head_loras=9"], ["head_loras=bad"], ["head_loras=1"] * 2):
            engine.head_loras = server.head_lora.capacity(caps)
            self.assertEqual(engine.head_loras, 0)
            with self.assertRaises(ValueError):
                engine._gen_keys(req)

    def test_empty_selection_matches_omitting_lora(self):
        engine = object.__new__(server.StrataEngine)
        engine.nemochonk_engine = True
        req = {"temperature": 0.5, "seed": 42, "top_k": 20}
        for count in (0, 2):
            engine.head_loras = count
            expected = engine._gen_keys(req)
            for value in (None, []):
                with self.subTest(count=count, value=value):
                    empty = dict(req, lora=value)
                    server.refuse_for_split(engine, empty)
                    self.assertEqual(engine._gen_keys(empty), expected)

    def test_scales_apply_to_just_one_request(self):
        engine = object.__new__(server.StrataEngine)
        engine.nemochonk_engine = True
        engine.head_loras = 2
        keys = engine._gen_keys
        first = {"lora": [{"id": 1, "scale": 0.5}, {"id": 0, "scale": 1}]}
        self.assertIn(" head_lora=1.0,0.5", keys(first))
        self.assertIn(" head_lora=0.0,0.5", keys({"lora": first["lora"][:1]}))
        self.assertNotIn("head_lora", keys({"lora": []}))
        self.assertNotIn("head_lora", keys({}))

    def test_refuse_bad_selections_before_generation(self):
        engine = object.__new__(server.StrataEngine)
        engine.nemochonk_engine = True
        engine.head_loras = 0
        item = {"id": 0, "scale": 1}
        with self.assertRaises(ValueError):  # no adapters were loaded
            server.refuse_for_split(engine, {"lora": [item]})
        engine.head_loras = 2
        server.refuse_for_split(engine, {"lora": [item]})
        for bad in (False, 0, "", {}, "path", [item, item], [dict(item, id=True)], [dict(item, id=2)],
                    [dict(item, id=-1)], [dict(item, path="file")], [{}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                server.refuse_for_split(engine, {"lora": bad})
        for value in (-1, 3, False, "1", float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                server.refuse_for_split(engine, {"lora": [dict(item, scale=value)]})


if __name__ == "__main__":
    unittest.main()
