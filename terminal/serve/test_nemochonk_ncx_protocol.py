"""ncx (nc-cuda's runtime for our .strata packs: engine/src/nemochonk/ncx/ncx_serve.inc) speaks serve's line protocol with an INFO line that has no `tier=` / `kv=` / expert tier counts and a DONE line of 11 fields
(`DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_acc> <mtp_drafted> <reused> <expert_hits> <expert_lookups>`).  serve's reader and NemoChonk's stats view take both as they are."""

from __future__ import annotations

import sys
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


if __name__ == "__main__":
    unittest.main()
