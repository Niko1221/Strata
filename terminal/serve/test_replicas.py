"""Data-parallel replicas (serve/replicas.py): the config, the router, and the real Service over HTTP with two fake
engines (the fake of test_parallel.py) behind a ReplicaEngine.  Also the replicas over different engine families (an
NVIDIA and an AMD card on one PC): the config's "backend", the per-replica engine resolution and the card variables."""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.replicas import (BLOCK, ReplicaConfigError, ReplicaEngine, Router, check_backends, cpu_sets, gpu_groups,
                            parse_replicas_spec, remove_arena, replica_backends, replica_cfg, shared_arena_plan,
                            sweep_stale_arenas)
from serve.server import ByteTokenizer, Service, StrataEngine, serve
from serve.test_parallel import FAKE_BATCH
from strata_control import engine_component as ec
from strata_control import targets


class Config(unittest.TestCase):
    def test_a_number_cuts_the_gpu_list(self):
        self.assertEqual(gpu_groups({"gpu": [0, 1, 2, 3], "replicas": 2}), [[0, 1], [2, 3]])
        self.assertEqual(gpu_groups({"gpu": "0,1,2,3", "replicas": 4}), [[0], [1], [2], [3]])
        self.assertEqual(gpu_groups({"gpu": [0, 1], "replicas": 1}), [])
        self.assertEqual(gpu_groups({"gpu": [0, 1]}), [])

    def test_named_groups(self):
        self.assertEqual(gpu_groups({"replicas": [{"gpus": [0, 1]}, {"gpus": [2]}]}), [[0, 1], [2]])
        self.assertEqual(gpu_groups({"replicas": [{"gpus": [0, 1]}]}), [])

    def test_mistakes_are_said(self):
        for cfg in ({"gpu": [0, 1, 2], "replicas": 2}, {"replicas": 2}, {"replicas": "2"},
                    {"replicas": [{"gpus": [0, 1]}, {"gpus": [1, 2]}]}, {"replicas": [{"gpus": []}, {"gpus": [1]}]}):
            with self.assertRaises(ReplicaConfigError, msg=cfg):
                gpu_groups(cfg)

    def test_replica_cfg(self):
        cfg = {"gpu": [0, 1, 2, 3], "args": ["--x"], "log": "/l/strata.log", "hip_ordinal": 1, "env": {"A": "1"},
               "expert_profile_save": "/p/prof.bin",
               "replicas": [{"gpus": [0, 1], "env": {"B": 2}}, {"gpus": [2, 3], "args": ["--y"]}]}
        a, b = replica_cfg(cfg, 0, [0, 1]), replica_cfg(cfg, 1, [2, 3])
        self.assertEqual((a["gpu"], b["gpu"]), ([0, 1], [2, 3]))
        self.assertEqual((a["log"], b["log"]), ("/l/strata.r0.log", "/l/strata.r1.log"))
        self.assertEqual(a["env"], {"A": "1", "B": "2"})
        self.assertEqual(b["args"], ["--x", "--y"])
        self.assertNotIn("replicas", a)
        self.assertNotIn("hip_ordinal", a)
        self.assertEqual(a["expert_profile_save"], "/p/prof.r0.bin")
        self.assertEqual(cfg["args"], ["--x"])                       # the original is untouched
        self.assertEqual(replica_cfg({"gpu": [0, 1], "args": []}, 0, [3])["gpu"], 3)

    def test_cpu_sets_off(self):
        self.assertIsNone(cpu_sets(2, enabled=False))
        self.assertIsNone(cpu_sets(1))


class Routing(unittest.TestCase):
    def test_matched_prefix_per_replica(self):
        r = Router(3)
        a = list(range(BLOCK * 4))
        r.note(0, a)
        r.note(1, a[:BLOCK * 2])
        self.assertEqual(r.matched(a + [9] * 70), [BLOCK * 4, BLOCK * 2, 0])
        self.assertEqual(r.matched([7] * 200), [0, 0, 0])
        r.forget(0)
        self.assertEqual(r.matched(a), [0, BLOCK * 2, 0])

    def test_the_index_is_bounded(self):
        r = Router(2, cap=10)
        for i in range(50):
            r.note(i % 2, [i] * (BLOCK * 2))
        self.assertLessEqual(len(r.blocks), 10)


class FakeEngine:
    def __init__(self, n=4):
        self.batch, self.up = n, True
        self.max_context = 4096
        self.info = {}
        self.last = {}

    def alive(self):
        return self.up

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        yield 7


class RouteChoice(unittest.TestCase):
    def test_least_loaded_then_affinity(self):
        e = ReplicaEngine([FakeEngine(), FakeEngine()], load_tokens=3000)
        picks = [e.route([i] * 100) for i in range(4)]             # nothing cached: spread
        self.assertEqual(sorted(picks), [0, 0, 1, 1])
        ids = list(range(BLOCK * 8))
        e.inflight = [0, 0]
        k = e.route(ids)
        e.router.note(k, ids)
        e.inflight = [0, 0]
        self.assertEqual(e.route(ids + [5] * 10), k)                # the conversation goes back
        e.inflight = [0, 0]
        e.inflight[k] = 1                                           # 512 tokens held < 3000 per running request
        self.assertNotEqual(e.route(ids + [5] * 10), k)

    def test_a_long_prefix_outweighs_load(self):
        e = ReplicaEngine([FakeEngine(), FakeEngine()], load_tokens=3000)
        ids = list(range(BLOCK * 200))                              # 12,800 tokens held on replica 0
        e.router.note(0, ids)
        e.inflight = [2, 0]
        self.assertEqual(e.route(ids + [1]), 0)
        e.inflight = [5, 0]
        self.assertEqual(e.route(ids + [1]), 1)

    def test_a_dead_replica_is_skipped(self):
        a, b = FakeEngine(), FakeEngine()
        e = ReplicaEngine([a, b])
        e.heal = lambda: None
        ids = list(range(BLOCK * 3))
        e.router.note(0, ids)
        a.up = False
        self.assertEqual(e.route(ids), 1)
        b.up = False
        self.assertEqual(e.route(ids), -1)

    def test_nonfinite_forgets_the_replica(self):
        """#879: after DONE ... nonfinite the engine holds no conversation: the router forgets that replica."""
        from serve.server import EngineNonFinite

        class NonFinite(FakeEngine):
            def generate(self, ids, max_new, sampling, cancel):
                yield 7
                raise EngineNonFinite("the engine's logits became non-finite (#879)")

        e = ReplicaEngine([NonFinite(), NonFinite()])
        other, ids = [9] * (BLOCK * 4), list(range(BLOCK * 3))
        e.router.note(0, other)
        e.router.note(1, other)
        k = 0
        e.inflight[k] += 1                                          # as route() counts it
        with mock.patch.object(e, "route", return_value=k):
            with self.assertRaises(EngineNonFinite):
                list(e.generate(ids, 10, {}, threading.Event()))
        self.assertEqual(e.router.matched(ids)[k], 0)
        self.assertEqual(e.router.matched(other)[k], 0)             # its older conversations too
        self.assertEqual(e.router.matched(other)[1 - k], len(other))
        self.assertEqual(e.inflight[k], 0)

    def test_batch_is_the_sum(self):
        self.assertEqual(ReplicaEngine([FakeEngine(4), FakeEngine(4)]).batch, 8)
        self.assertEqual(ReplicaEngine([FakeEngine(0), FakeEngine(0)]).batch, 2)

    def test_heterogeneous_slots_are_never_overfilled(self):
        e = ReplicaEngine([FakeEngine(16), FakeEngine(32)])
        e.prefill_ewma = [20000.0, 4000.0]
        gate = threading.Barrier(48)
        picks = []
        def choose():
            gate.wait()
            picks.append(e.route([17] * 300))
        threads = [threading.Thread(target=choose) for _ in range(48)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
            self.assertFalse(t.is_alive())
        self.assertEqual((picks.count(0), picks.count(1)), (16, 32))
        self.assertEqual(e.inflight, [16, 32])
        # The fast replica immediately gets the next request as soon as a slot is free.
        e.inflight[0] -= 1
        self.assertEqual(e.route([17] * 300), 0)
        self.assertEqual(e.inflight, [16, 32])

    def test_equal_capacities_preserve_affinity_until_speed_skew_is_known(self):
        e = ReplicaEngine([FakeEngine(4), FakeEngine(4)], load_tokens=1)
        ids = list(range(BLOCK * 20))
        e.router.note(0, ids)
        e.inflight = [4, 0]
        self.assertEqual(e.route(ids), 0)
        e.inflight = [4, 0]
        e.decode_ewma = [100, 20]
        self.assertEqual(e.route(ids), 1)
        # Once every replica is saturated, retain the cost ordering rather than refusing work.
        e.inflight = [4, 4]
        self.assertEqual(e.route(ids), 0)

    def test_idle_falls_back_to_decode_speed_until_prefill_is_known(self):
        e = ReplicaEngine([FakeEngine(16), FakeEngine(32)])
        for k, rate in enumerate((70, 21)):
            e._observe_speed(k, {"prompt_read": 63, "prompt_ms": 10, "generated": 512,
                                 "decode_tok_s": rate, "finish": "length"}, 63, None)
        self.assertEqual(e.prefill_ewma, [None, None])
        self.assertEqual(e.decode_ewma, [70, 21])
        e.routed = [1000, 1]
        self.assertEqual(e.route([7] * 13700), 0)
        e.inflight = [0, 0]
        e.prefill_ewma = [10000, None]
        self.assertEqual(e.route([7] * 13700), 0)
        # A cached prefix still wins over decode-speed tie-breaking.
        ids = list(range(BLOCK * 100))
        e.router.note(1, ids)
        e.inflight = [0, 0]
        self.assertEqual(e.route(ids), 1)
        # A partial decode sample must not bias the routing.
        e.inflight = [0, 0]
        e.prefill_ewma = [None, None]
        e.decode_ewma = [70, None]
        self.assertEqual(e.route([9] * 300), 1)


    def test_speeds_override_historical_request_counts_and_long_prefill_cost(self):
        e = ReplicaEngine([FakeEngine(16), FakeEngine(32)])
        e._observe_speed(0, {"prompt_read": 13700, "prompt_ms": 685, "generated": 50, "decode_ms": 100}, 13700, None)
        e._observe_speed(1, {"prompt_read": 13700, "prompt_ms": 3425, "generated": 20, "decode_ms": 100}, 13700, None)
        self.assertEqual(e.prefill_ewma, [20000, 4000])
        self.assertEqual(e.decode_ewma, [500, 200])
        e.routed = [1000, 10]
        self.assertEqual(e.route([0] * 13700), 0)
        e.inflight = [0, 0]
        # Zero unmatched tokens: speed breaks a cost tie before historical request counts.
        self.assertEqual(e.route([]), 0)
        e.inflight = [0, 0]
        picks = [e.route([i] * 13700) for i in range(4)]
        self.assertEqual(picks, [0, 0, 0, 0])
        # A long cached prefix still wins when it removes the slower replica's prefill.
        ids = list(range(BLOCK * 200))
        e.router.note(1, ids)
        e.inflight = [0, 0]
        self.assertEqual(e.route(ids), 1)

    def test_equal_and_partial_speeds_preserve_original_order(self):
        for speeds in ([None, None], [2000, None], [2000, 2000], [2000, 2050]):
            e = ReplicaEngine([FakeEngine(), FakeEngine()])
            e.prefill_ewma = speeds
            e.routed = [5, 0]
            self.assertEqual(e.route([1] * 300), 1)

    def test_speed_observation_ignores_invalid_short_and_cancelled(self):
        e = ReplicaEngine([FakeEngine(), FakeEngine()])
        for figures in ({"prompt_read": 255, "prompt_ms": 1},
                        {"prompt_read": 512, "prompt_ms": float("nan")},
                        {"prompt_read": 513, "prompt_ms": 1},
                        {"reused": float("nan"), "prompt_ms": 1},
                        {"reused": -1, "prompt_ms": 1},
                        {"prompt_read": 512, "prompt_ms": 20, "finish": "cancel"}):
            e._observe_speed(0, figures, 512, None)
        self.assertIsNone(e.prefill_ewma[0])
        e._observe_speed(0, {"prompt_read": 512, "prompt_ms": 100}, 512, None)
        e._observe_speed(0, {"prompt_read": 512, "prompt_ms": 50}, 512, None)
        self.assertAlmostEqual(e.prefill_ewma[0], 6144)
        e._observe_speed(1, {"prompt_read": 512}, 512, 0.25)
        self.assertEqual(e.prefill_ewma[1], 2048)

    def test_generate_uses_its_own_done_figures_and_does_not_learn_from_close(self):
        class Timed(FakeEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                yield 7
                self.last = {"prompt_read": len(ids), "prompt_ms": 100, "generated": 1, "decode_ms": 10, "finish": "stop"}
        a, b = Timed(), Timed()
        e = ReplicaEngine([a, b])
        with mock.patch.object(e, "route", return_value=0):
            e.inflight[0] += 1
            self.assertEqual(list(e.generate([1] * 512, 1, {}, None)), [7])
        self.assertEqual(e.prefill_ewma[0], 5120)
        self.assertEqual(e.decode_ewma[0], 100)
        with mock.patch.object(e, "route", return_value=1):
            e.inflight[1] += 1
            gen = e.generate([2] * 512, 1, {}, None)
            self.assertEqual(next(gen), 7)
            gen.close()
        self.assertIsNone(e.prefill_ewma[1])
        self.assertEqual(e.inflight, [0, 0])


    def test_drained_frontend_stop_learns_but_client_cancel_does_not(self):
        class Drained(FakeEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                try:
                    yield 7
                finally:
                    self.last = {"prompt_read": len(ids), "prompt_ms": 100, "finish": "cancel"}
        e = ReplicaEngine([Drained(), Drained()])
        for k in (0, 1):
            cancel = threading.Event()
            with mock.patch.object(e, "route", return_value=k):
                e.inflight[k] += 1
                gen = e.generate([1] * 512, 1, {}, cancel)
                self.assertEqual(next(gen), 7)
                if k == 1:
                    cancel.set()
                gen.close()
        self.assertEqual(e.prefill_ewma, [5120, None])
        self.assertEqual(e.inflight, [0, 0])


    def test_selected_replica_is_reported_for_solo_requests_too(self):
        engine = ReplicaEngine([FakeEngine(), FakeEngine()])
        engine.inflight[0] = 1
        cancel = threading.Event()
        selected = []
        cancel._strata_replica_selected = selected.append
        self.assertEqual(list(engine.generate([1, 2], 1, {}, cancel)), [7])
        self.assertEqual(selected, [1])


class ReusedRouting(unittest.TestCase):
    """live.reused is read from the replica that serves the request, never from a finished request's stale value."""

    def test_the_request_replica_is_read(self):
        a, b = FakeEngine(), FakeEngine()
        a.reused, b.reused = 0, 1234
        e = ReplicaEngine([a, b])
        e.tl.cur = b
        self.assertEqual(e.reused, 1234)
        e.tl.cur = a
        self.assertEqual(e.reused, 0)                               # its own request holds no prefix: 0, not b's

    def test_the_status_thread_reads_the_replica_with_a_request_in_flight(self):
        a, b = FakeEngine(), FakeEngine()
        a.reused, b.reused = 1234, 500                              # a: finished earlier (stale); b: reading now
        e = ReplicaEngine([a, b])
        e.inflight = [0, 1]
        self.assertEqual(e.reused, 500)
        b.reused = 0                                                # b's request resumes nothing
        self.assertEqual(e.reused, 0)
        e.inflight = [0, 0]
        self.assertEqual(e.reused, 0)

    def test_progress_is_read_from_the_replica_in_flight(self):
        a, b = FakeEngine(), FakeEngine()
        a.progress = (12000, 12000)                                 # a: finished earlier (stale)
        b.progress = None                                           # b: reading now, no chunk yet
        e = ReplicaEngine([a, b])
        e.inflight = [0, 1]
        self.assertIsNone(e.progress)                               # strict 0 before the first confirmed chunk
        b.progress = (10, 100)
        self.assertEqual(e.progress, (10, 100))
        e.inflight = [0, 0]
        self.assertIsNone(e.progress)

    def test_prefill_rate_is_read_from_the_replica_in_flight(self):
        a, b = FakeEngine(), FakeEngine()
        a.prefill_tok_s_mean = 4000.0                               # a: finished earlier (stale)
        b.prefill_tok_s_mean = None
        e = ReplicaEngine([a, b])
        e.inflight = [0, 1]
        self.assertIsNone(e.prefill_tok_s_mean)
        b.prefill_tok_s_mean = 123.4
        self.assertEqual(e.prefill_tok_s_mean, 123.4)
        e.inflight = [0, 0]
        self.assertIsNone(e.prefill_tok_s_mean)


class ReplicaService(unittest.TestCase):
    def start(self, slots=4, n=2):
        import serve.server as server
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_strata.py"
        script.write_text(FAKE_BATCH, encoding="utf-8")
        real = server.subprocess.Popen
        self.logs = [Path(self.tmp.name) / f"r{i}.log" for i in range(n)]
        engines = []
        for i in range(n):
            extra = (["--batch", str(slots)] if slots else []) + ["--log", str(self.logs[i])]
            with mock.patch.object(server.subprocess, "Popen",
                                   lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                engines.append(StrataEngine("strata", extra))
        self.engine = ReplicaEngine(engines)
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
        if getattr(self, "engine", None):
            self.engine.unload()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def post(self, messages, max_tokens=64):
        body = {"messages": messages, "max_tokens": max_tokens, "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())["choices"][0]["message"]["content"]

    def chat(self, text, max_tokens=64):
        return self.post([{"role": "user", "content": text}], max_tokens)

    def test_large_prompt_records_a_real_request_prefill_rate(self):
        self.start()
        self.chat("hello " * 100, max_tokens=16)
        self.assertEqual(sum(v is not None for v in self.engine.prefill_ewma), 1)
        self.assertTrue(any(v is not None and v > 0 for v in self.engine.prefill_ewma))


    def served(self):
        return [sum(1 for l in p.read_text().splitlines() if l.split()[0] in ("GEN", "BGEN")) if p.exists() else 0
                for p in self.logs]

    def burst(self, prompts):
        out = [None] * len(prompts)

        def one(i):
            out[i] = self.chat(prompts[i])
        ts = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return out

    def test_requests_spread_over_both_and_answers_are_the_solo_answer(self):
        self.start()
        solo = self.chat("hello there")
        before = self.served()
        out = self.burst([f"request number {i} " + "x" * 300 for i in range(6)])
        got = [b - a for a, b in zip(before, self.served())]
        self.assertTrue(all(g >= 2 for g in got), got)
        self.assertEqual(set(out), {solo})

    def test_metrics_and_status_see_all_slots(self):
        self.start()
        self.assertEqual(self.svc.v1_status()["concurrency"]["serving"], 8)
        m = self.svc.metrics()
        self.assertEqual(len(m["live"]["slots"]), 8)
        self.assertEqual([r["replica"] for r in m["live"]["replicas"]], [0, 1])
        self.assertEqual(m["engine"]["replicas"], 2)

    def test_terminal_telemetry_correlates_second_replica_without_global_sample_claim(self):
        self.start()
        self.svc.replica_gpu_groups = [[0, 1], [2, 3]]
        second = self.engine.engines[1]
        request_id = "abcdef012345"
        second.slot_live[1] = {"request_id": request_id, "state": "reading", "prompt_tokens": 100,
                               "prompt_read": 12, "generated": 0, "started": time.time(), "first_token": None}
        first = self.engine.engines[0]
        first.terminal_batch_sample = {"windows": 2, "processed_rows": 8, "active_rows": 4,
                                       "elapsed_ms": 1000, "observed_monotonic": time.monotonic()}
        second.terminal_batch_sample = {"windows": 2, "processed_rows": 6, "active_rows": 4,
                                        "elapsed_ms": 1000, "observed_monotonic": time.monotonic()}
        first.terminal_stage_sample = {"elapsed_us": 1_000_000, "in_flight_us": [800_000, 600_000],
                                       "observed_monotonic": time.monotonic()}
        second.terminal_stage_sample = {"elapsed_us": 1_000_000, "in_flight_us": [700_000, 500_000],
                                        "observed_monotonic": time.monotonic()}
        self.svc.backend = "cuda"
        for child, cards in ((first, [0, 1]), (second, [2, 3])):
            child.spawn = (*child.spawn[:4], {"CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                                              "CUDA_VISIBLE_DEVICES": ",".join(map(str, cards))},
                           *child.spawn[5:])
            child.terminal_stages = [
                {"stage": 0, "layer_start": 0, "layer_end": 19, "engine_ordinal": 0},
                {"stage": 1, "layer_start": 20, "layer_end": 39, "engine_ordinal": 1}]
        with self.svc.status_lock:
            self.svc.terminal_requests[request_id] = {"id": request_id, "state": "waiting",
                                                       "queued_at": time.time(), "admitted_at": time.time(),
                                                       "prompt_tokens": 100}
        with urllib.request.urlopen(self.base + "/v1/telemetry", timeout=10) as response:
            snapshot = json.load(response)
        slot = snapshot["work"]["slots"][5]
        self.assertEqual((slot["slot"], slot["replica"], slot["group"], slot["request_id"]),
                         (5, 1, 1, request_id))
        request = snapshot["work"]["requests"][0]
        self.assertEqual((request["slot"], request["replica"], request["group"], request["state"]),
                         (5, 1, 1, "reading"))
        self.assertEqual(snapshot["work"]["groups"], 2)
        self.assertIsNone(snapshot["work"]["effective_rows_window"])
        self.assertEqual([(row["replica"], row["batch_sample_rows"], row["batch_sample_active_rows"])
                          for row in snapshot["work"]["replica_batches"]], [(0, 8, 4), (1, 6, 4)])
        self.assertEqual([(row["replica"], row["stage_in_flight_us"])
                          for row in snapshot["work"]["replica_stage_samples"]],
                         [(0, [800_000, 600_000]), (1, [700_000, 500_000])])
        self.assertNotIn("stage_in_flight_us", snapshot["work"])
        self.assertEqual(snapshot["topology"]["stages"], [])
        self.assertEqual(snapshot["topology"]["replica_stages"][1]["stages"][1]["device_index"], 3)
        self.assertEqual(snapshot["topology"]["replica_devices"],
                         [{"replica": 0, "devices": [0, 1], "backend": "cuda"},
                          {"replica": 1, "devices": [2, 3], "backend": "cuda"}])
        second.spawn = (*second.spawn[:4], {"CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                                            "CUDA_VISIBLE_DEVICES": "9,3"}, *second.spawn[5:])
        with urllib.request.urlopen(self.base + "/v1/telemetry", timeout=10) as response:
            mismatch = json.load(response)
        self.assertIsNone(mismatch["topology"]["replica_stages"][1]["stages"][0]["device_index"])
        self.assertEqual(mismatch["topology"]["replica_stages"][1]["stages"][1]["device_index"], 3)

    def test_engines_without_slots_run_one_each_at_once(self):
        self.start(slots=0)
        out = self.burst(["a" * 40, "b" * 40])
        self.assertEqual(self.served(), [1, 1])
        self.assertEqual(len(set(out)), 1)

    def test_a_conversation_goes_back_to_its_replica(self):
        self.start()
        first = "begin " + "lorem ipsum " * 40
        reply = self.chat(first)
        k = self.served().index(1)
        self.post([{"role": "user", "content": first}, {"role": "assistant", "content": reply},
                   {"role": "user", "content": "and then?"}], 16)
        self.assertEqual(self.served()[k], 2)

    def test_a_replica_that_died_is_skipped(self):
        self.start()
        self.engine.heal = lambda: None
        self.engine.engines[0].proc.kill()
        self.engine.engines[0].proc.wait()
        self.assertTrue(self.engine.alive())
        for i in range(3):
            self.assertIn("ok, done.", self.chat(f"after the loss {i}"))
        self.assertEqual(self.served()[1], 3)


class SharedArena(unittest.TestCase):
    """The opt-in shared expert arena of the replicas (shared_arena_plan): when it is used, when it is not, what a stale
    file means."""
    CFG = {"replica_shared_arena": True, "args": ["--pack", "/p"], "gpu": [0, 1]}

    def plan(self, cfg=None, n=2, tmp=None, **kw):
        return shared_arena_plan(cfg or self.CFG, n, shm=tmp, platform=kw.pop("platform", "linux"),
                                 environ=kw.pop("environ", {}), free_bytes=kw.pop("free_bytes", 100 << 30),
                                 use_memfd=kw.pop("use_memfd", False), **kw)

    def test_off_by_default_and_for_one_engine(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.plan({"args": []}, tmp=d), (None, ""))
            self.assertEqual(self.plan(n=1, tmp=d), (None, ""))
            self.assertEqual(self.plan({"args": []}, tmp=d, environ={"STRATA_REPLICA_SHARED_ARENA": "0"}), (None, ""))

    def test_on_by_config_or_environment(self):
        with tempfile.TemporaryDirectory() as d:
            path, note = self.plan(tmp=d)
            self.assertTrue(path and path.startswith(d) and path.endswith(".bin"), path)
            self.assertIn("once", note)
            path2, _ = self.plan({"args": []}, tmp=d, environ={"STRATA_REPLICA_SHARED_ARENA": "1"})
            self.assertTrue(path2)
            self.assertEqual(path, path2)      # (one server: one file)

    def test_windows_gets_a_named_section(self):
        with tempfile.TemporaryDirectory() as d:
            path, note = self.plan(tmp=d, platform="win32")
            self.assertTrue(path and path.startswith("win:Local") and "strata-replicas-" in path, path)
            self.assertIn("Windows section", note)
            remove_arena(path)                 # (nothing to remove: harmless)

    def test_only_where_there_is_an_arena_to_share(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(self.plan(tmp=d, platform="darwin")[0])
            for flag in ("--mmap-experts", "--resident-experts", "--resident-budget-gib", "--shared-expert-arena"):
                self.assertIsNone(self.plan({**self.CFG, "args": ["--pack", "/p", flag]}, tmp=d)[0], flag)
            self.assertIsNone(self.plan({**self.CFG, "replicas": [{"gpus": [0], "args": ["--mmap-experts"]}, {"gpus": [1]}]}, tmp=d)[0])

    def test_no_room_or_no_shm_says_so_and_falls_back(self):
        with tempfile.TemporaryDirectory() as d:
            path, note = self.plan(tmp=d, free_bytes=2 << 30)
            self.assertIsNone(path)
            self.assertIn("2.0 GiB free", note)
            path, note = self.plan(tmp=d + "/nope")
            self.assertIsNone(path)
            self.assertIn("not usable", note)

    def test_a_stale_file_goes_a_live_one_stays(self):
        with tempfile.TemporaryDirectory() as d:
            uid = __import__("os").getuid() if hasattr(__import__("os"), "getuid") else 0
            dead = Path(d) / f"strata-replicas-{uid}-2999999.bin"
            live = Path(d) / f"strata-replicas-{uid}-{__import__('os').getpid()}.bin"
            other = Path(d) / f"strata-replicas-{uid + 1}-2999999.bin"
            junk = Path(d) / "strata-replicas-x.bin"
            for f in (dead, live, other, junk):
                f.write_bytes(b"x")
            with mock.patch("serve.replicas._pid_alive", side_effect=lambda pid: pid != 2999999):
                gone = sweep_stale_arenas(d, uid)
            self.assertEqual(gone, [dead.name])
            self.assertFalse(dead.exists())
            self.assertTrue(live.exists() and other.exists() and junk.exists())

    @unittest.skipUnless(hasattr(__import__("os"), "memfd_create") and sys.platform.startswith("linux"), "Linux memfd")
    def test_a_memfd_is_not_limited_by_dev_shm_and_is_closed_at_the_end(self):
        import os
        path, note = shared_arena_plan(self.CFG, 2, platform="linux", environ={}, free_bytes=100 << 30, use_memfd=True)
        self.assertTrue(path and path.startswith(f"/proc/{os.getpid()}/fd/"), path)
        fd = int(path.rsplit("/", 1)[1])
        os.ftruncate(fd, 1 << 20)
        self.assertEqual(os.fstat(fd).st_size, 1 << 20)
        with open(path, "r+b") as other:          # (how an engine opens it)
            other.seek(100)
            other.write(b"x")
        remove_arena(path)
        with self.assertRaises(OSError):
            os.fstat(fd)
        remove_arena(path)                         # (twice: harmless)

    @unittest.skipUnless(hasattr(__import__("os"), "memfd_create") and sys.platform.startswith("linux"), "Linux memfd")
    def test_a_memfd_arena_warns_when_the_engines_will_not_all_fit(self):
        cfg = {**self.CFG, "model_name": "qwen3.8-flash-next-iq3_s"}
        path, note = shared_arena_plan(cfg, 2, platform="linux", environ={}, free_bytes=57 << 30, use_memfd=True)
        try:
            self.assertTrue(path)
            self.assertIn("WARNING", note)
            self.assertIn("may not fit", note)
        finally:
            remove_arena(path)
        path, note = shared_arena_plan(cfg, 2, platform="linux", environ={}, free_bytes=120 << 30, use_memfd=True)
        try:
            self.assertNotIn("WARNING", note)
        finally:
            remove_arena(path)

    def test_a_memfd_needs_free_ram(self):
        path, note = shared_arena_plan(self.CFG, 2, platform="linux", environ={}, free_bytes=2 << 30, use_memfd=True)
        self.assertIsNone(path)
        self.assertIn("2.0 GiB of RAM", note)

    def test_removing_twice_or_nothing_is_harmless(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.bin"
            f.write_bytes(b"x")
            remove_arena(str(f))
            remove_arena(str(f))
            remove_arena(None)
            self.assertFalse(f.exists())

    def test_the_replica_engine_unlinks_the_file_at_close(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.bin"
            f.write_bytes(b"x")

            class E:
                def close(self):
                    pass
            r = ReplicaEngine([E(), E()])
            r.__dict__["arena_file"] = str(f)
            r.close()
            self.assertFalse(f.exists())


def fake_package(root: Path, backend: str, *, version="0.1.45") -> Path:
    """A fake engine package the way packaging lays one out (as tests/terminal/test_engine_component.py does): a manifest
    and the files it hashes.  Never run: the tests resolve it and start a fake engine in its place."""
    pc = targets.host_platform()
    exe = "strata.exe" if os.name == "nt" else "strata"
    folder = root / "engine" / f"{version}-{pc}-{backend}"
    folder.mkdir(parents=True, exist_ok=True)
    payload = {exe: b"not-a-real-engine-" + version.encode(), "BUILD.json": json.dumps({"version": version}).encode()}
    files = []
    for name, data in payload.items():
        (folder / name).write_bytes(data)
        files.append({"path": name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    if os.name != "nt":
        (folder / exe).chmod(0o755)
    manifest = {"schema_version": 1, "id": "strata-engine", "version": version, "platform": pc,
                "backend": backend, "entrypoint": exe, "files": files}
    (folder / ec.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    return folder


class MixedBackendConfig(unittest.TestCase):
    """The config's "backend" per replica (docs/REPLICAS.md): an NVIDIA and an AMD card on one PC, each replica on its
    own engine family."""

    def test_entries_may_name_their_engine_family(self):
        cfg = {"replicas": [{"gpus": [0], "backend": "cuda"}, {"gpus": [0], "backend": "amd"}]}
        self.assertEqual(gpu_groups(cfg), [[0], [0]])          # card 0 of each family: two cards on a mixed PC
        self.assertEqual(replica_backends(cfg), ["cuda", "hip"])

    def test_a_variant_word_names_its_family(self):
        cfg = {"replicas": [{"gpus": [0], "backend": "hip-rdna2"}, {"gpus": [1], "backend": "nvidia"}]}
        self.assertEqual(replica_backends(cfg), ["hip", "cuda"])

    def test_a_name_that_is_not_a_family_stops_the_start(self):
        for bad in ("tpu", "vulkan"):
            with self.assertRaises(ReplicaConfigError, msg=bad):
                gpu_groups({"replicas": [{"gpus": [0], "backend": bad}, {"gpus": [1]}]})

    def test_an_entry_exe_must_not_be_empty(self):
        with self.assertRaises(ReplicaConfigError):
            gpu_groups({"replicas": [{"gpus": [0], "exe": ""}, {"gpus": [1]}]})

    def test_a_card_is_still_one_replica_within_its_numbering(self):
        with self.assertRaises(ReplicaConfigError):
            gpu_groups({"replicas": [{"gpus": [0], "backend": "cuda"}, {"gpus": [0], "backend": "nvidia"}]})
        with self.assertRaises(ReplicaConfigError):
            gpu_groups({"replicas": [{"gpus": [0]}, {"gpus": [0]}]})
        with self.assertRaises(ReplicaConfigError):            # the config's engine is CUDA: entry 0 numbers as it does
            gpu_groups({"backend": "cuda", "replicas": [{"gpus": [0]}, {"gpus": [0], "backend": "cuda"}]})

    def test_replica_backends_without_replicas(self):
        self.assertEqual(replica_backends({"gpu": [0, 1]}), [])
        self.assertEqual(replica_backends({"gpu": [0, 1], "replicas": 2}), [None, None])
        self.assertEqual(replica_backends({"replicas": [{"gpus": [0]}]}), [])     # one group: no replicas

    def test_replica_cfg_carries_the_backend_and_exe(self):
        cfg = {"gpu": [0, 1], "replicas": [{"gpus": [0], "backend": "amd"}, {"gpus": [1], "exe": "/e/strata"}]}
        a, b = replica_cfg(cfg, 0, [0]), replica_cfg(cfg, 1, [1])
        self.assertEqual(a["backend"], "hip")
        self.assertEqual(b["exe"], "/e/strata")
        self.assertNotIn("backend", b)
        self.assertNotIn("replicas", a)
        self.assertEqual(cfg["replicas"][0]["backend"], "amd")          # the original is untouched

    def test_check_backends(self):
        check_backends(["cuda", "hip"], makes={"cuda", "hip"}, platform="windows-x86_64")       # committed, cards here
        check_backends([None, "cpu"], makes={"cuda"}, platform="windows-x86_64")
        with self.assertRaises(ReplicaConfigError) as caught:
            check_backends([None, "hip"], makes={"cuda"}, platform="windows-x86_64")
        self.assertIn("replica 1", str(caught.exception))
        self.assertIn("AMD", str(caught.exception))
        with self.assertRaises(ReplicaConfigError):
            check_backends(["sycl"], makes={"sycl"}, platform="macos-arm64")     # not committed on a Mac
        with self.assertRaises(ReplicaConfigError):
            check_backends(["metal"], makes=set(), platform="windows-x86_64")    # a Mac family on Windows
        lines = []                                                              # cards that cannot be read: a line, and on
        check_backends(["hip"], makes=set(), platform="windows-x86_64", say=lines.append)
        self.assertEqual(len(lines), 1)
        check_backends(["metal"], makes=set(), platform="macos-arm64")          # no card make to check

    def test_parse_replicas_spec(self):
        self.assertEqual(parse_replicas_spec("2"), 2)
        self.assertEqual(parse_replicas_spec("cuda:0|hip:0"),
                         [{"gpus": [0], "backend": "cuda"}, {"gpus": [0], "backend": "hip"}])
        self.assertEqual(parse_replicas_spec("0|1"), [{"gpus": [0]}, {"gpus": [1]}])
        self.assertEqual(parse_replicas_spec("cuda:0,1|hip:2"),
                         [{"gpus": [0, 1], "backend": "cuda"}, {"gpus": [2], "backend": "hip"}])
        self.assertEqual(parse_replicas_spec("amd:0|nvidia:1"),
                         [{"gpus": [0], "backend": "hip"}, {"gpus": [1], "backend": "cuda"}])
        for bad in ("cuda:0", "hip:|cuda:1", "tpu:0|cuda:1", "cuda:x|hip:1", "cuda"):
            with self.assertRaises(ReplicaConfigError, msg=bad):
                parse_replicas_spec(bad)


class ReplicaEngineResolution(unittest.TestCase):
    """_replica_engine (serve/server.py): the entry's own "exe" wins; a replica that names a "backend" resolves the
    config's engine reference for that family - the CUDA and the HIP package of one PC side by side; a replica with
    neither keeps the engine the server resolved for the config."""

    def setUp(self):
        import serve.server as S
        self.S = S
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.exe = "strata.exe" if os.name == "nt" else "strata"
        self.cuda = fake_package(self.root, "cuda")
        self.hip = fake_package(self.root, "hip", version="0.1.46")
        env = mock.patch.dict(os.environ, {ec.ENV_DIR: str(self.root)})
        env.start()
        self.addCleanup(env.stop)

    def resolve(self, cfg, i, gpus, primary="/e/primary-strata"):
        rc = replica_cfg(cfg, i, gpus)
        return self.S._replica_engine(cfg, i, rc, primary, cfg.get("exe"), [])

    def test_a_replica_with_a_backend_resolves_that_families_package(self):
        cfg = {"exe": "component:strata-engine", "gpu": [0], "args": [],
               "replicas": [{"gpus": [0], "backend": "cuda"}, {"gpus": [0], "backend": "hip"}]}
        exe0, rc0 = self.resolve(cfg, 0, [0])
        exe1, rc1 = self.resolve(cfg, 1, [0])
        self.assertEqual(Path(exe0), self.cuda / self.exe)
        self.assertEqual(Path(exe1), self.hip / self.exe)
        self.assertEqual((rc0["backend"], rc1["backend"]), ("cuda", "hip"))
        self.assertEqual(rc1["lib_dirs"][0], str(self.hip))            # the package's own folders ride along
        self.assertNotIn("replicas", rc1)

    def test_the_entries_own_exe_wins(self):
        cfg = {"exe": "component:strata-engine", "gpu": [0],
               "replicas": [{"gpus": [0], "exe": str(self.hip / self.exe)}, {"gpus": [1]}]}
        exe, rc = self.resolve(cfg, 0, [0])
        self.assertEqual(exe, str(self.hip / self.exe))
        self.assertEqual(rc["lib_dirs"][0], str(self.hip))

    def test_a_replica_with_no_backend_keeps_the_resolved_engine(self):
        cfg = {"exe": "component:strata-engine", "gpu": [0, 1], "replicas": 2}
        exe, rc = self.resolve(cfg, 0, [0])
        self.assertEqual(exe, "/e/primary-strata")
        self.assertNotIn("backend", rc)

    def test_an_entry_whose_backend_is_the_configs_own_shares_the_engine(self):
        cfg = {"exe": "component:strata-engine", "backend": "cuda", "gpu": [0, 1],
               "replicas": [{"gpus": [0], "backend": "cuda"}, {"gpus": [1], "backend": "cuda"}]}
        exe, rc = self.resolve(cfg, 1, [1])
        self.assertEqual(exe, "/e/primary-strata")                    # the config's engine already is cuda: no second resolution
        self.assertEqual(rc["backend"], "cuda")                       # the entry still names its family (the cards' numbers)

    def test_an_entry_of_another_family_resolves_its_own_package(self):
        cfg = {"exe": "component:strata-engine", "backend": "hip", "gpu": [0],
               "replicas": [{"gpus": [0], "backend": "hip"}, {"gpus": [0], "backend": "cuda"}]}
        exe, rc = self.resolve(cfg, 1, [0])
        self.assertEqual(Path(exe), self.cuda / self.exe)             # the config says AMD; this entry says CUDA
        self.assertEqual(rc["backend"], "cuda")

    def test_a_plain_path_config_is_shared_by_every_replica(self):
        cfg = {"exe": "/e/strata", "gpu": [0, 1], "replicas": [{"gpus": [0], "backend": "hip"}, {"gpus": [1]}]}
        exe, rc = self.resolve(cfg, 1, [1])
        self.assertEqual(exe, "/e/primary-strata")                    # a fixed binary: the server's engine, for every replica
        self.assertNotIn("backend", rc)                               # this entry names none

    def test_a_missing_package_is_a_refusal_that_names_the_fix(self):
        import shutil
        shutil.rmtree(self.hip)                                       # only the CUDA package is installed
        cfg = {"exe": "component:strata-engine", "gpu": [0],
               "replicas": [{"gpus": [0], "backend": "cuda"}, {"gpus": [0], "backend": "hip"}]}
        with self.assertRaises(ec.EngineMissing) as caught:
            self.resolve(cfg, 1, [0])
        text = str(caught.exception)
        self.assertIn("hip", text)
        self.assertIn("strata install", text)                        # the fix is named; nothing is fetched


class StartReplicasMixed(unittest.TestCase):
    """start_replicas over the fake packages: each replica starts its own family's engine with its own cards' numbers,
    and a replica whose package is missing refuses before any engine starts."""

    def setUp(self):
        import serve.server as S
        self.S = S
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.exe = "strata.exe" if os.name == "nt" else "strata"
        self.cuda = fake_package(self.root, "cuda")
        self.hip = fake_package(self.root, "hip", version="0.1.46")
        env = mock.patch.dict(os.environ, {ec.ENV_DIR: str(self.root)})
        env.start()
        self.addCleanup(env.stop)
        self.started = []
        self.arg_lists = []
        outer = self

        class FakeEngine:
            def __init__(self, exe, args, cwd=None, log=None, env=None, lazy=False, **kw):
                outer.started.append((exe, dict(env or {})))
                outer.arg_lists.append(list(args))
                self.info = {}
                self.batch = 0

        self.engine_patch = mock.patch.object(S, "StrataEngine", FakeEngine)
        self.engine_patch.start()
        self.addCleanup(self.engine_patch.stop)

    def cfg(self):
        return {"exe": "component:strata-engine", "gpu": [0], "args": ["--pack", "/p"], "port": 8080,
                "replicas": [{"gpus": [0], "backend": "cuda"}, {"gpus": [0], "backend": "hip"}]}

    def test_each_replica_starts_its_own_engines_package(self):
        cfg = self.cfg()
        groups = gpu_groups(cfg)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            engine = self.S.start_replicas(cfg, groups, "/e/primary", False, exe_ref=cfg["exe"])
        self.assertEqual(sorted(exe for exe, _ in self.started),          # the engines start in threads: no order to assert
                         sorted([str(self.cuda / self.exe), str(self.hip / self.exe)]))
        self.assertIsInstance(engine, ReplicaEngine)
        self.assertEqual(len(engine.engines), 2)
        text = out.getvalue()
        self.assertIn("CUDA on card 0", text)
        self.assertIn("HIP on card 0", text)

    def test_each_engine_gets_its_own_families_card_variables(self):
        cfg = self.cfg()
        groups = gpu_groups(cfg)
        with contextlib.redirect_stdout(io.StringIO()):
            self.S.start_replicas(cfg, groups, "/e/primary", False, exe_ref=cfg["exe"])
        by_exe = {exe: env for exe, env in self.started}              # threads: pick each family's engine by its program
        env0, env1 = by_exe[str(self.cuda / self.exe)], by_exe[str(self.hip / self.exe)]
        self.assertEqual(env0.get("CUDA_VISIBLE_DEVICES"), "0")       # numbered as nvidia-smi numbers them
        self.assertEqual(env0.get("CUDA_DEVICE_ORDER"), "PCI_BUS_ID")
        self.assertEqual(env1.get("HIP_VISIBLE_DEVICES"), "0")        # numbered as HIP numbers them
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env1)
        self.assertNotIn("HIP_VISIBLE_DEVICES", env0)

    def test_replicas_of_different_engine_versions_get_no_shared_arena(self):
        cfg = {**self.cfg(), "replica_shared_arena": True}     # the fake packages are 0.1.45 (cuda) and 0.1.46 (hip)
        groups = gpu_groups(cfg)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.S.start_replicas(cfg, groups, "/e/primary", False, exe_ref=cfg["exe"])
        text = out.getvalue()
        self.assertIn("different versions", text)              # the reason is logged, not a silent refusal
        self.assertIn("0.1.45", text)
        self.assertIn("0.1.46", text)
        self.assertFalse(any("--shared-expert-arena" in args for args in self.arg_lists))

    def test_a_missing_package_refuses_before_any_engine_starts(self):
        import shutil
        shutil.rmtree(self.hip)
        cfg = self.cfg()
        groups = gpu_groups(cfg)
        with self.assertRaises(SystemExit) as caught:
            self.S.start_replicas(cfg, groups, "/e/primary", False, exe_ref=cfg["exe"])
        self.assertEqual(self.started, [])                            # nothing started: no model loaded for nothing
        text = str(caught.exception)
        self.assertIn("replica 1", text)
        self.assertIn("hip", text)

    def test_without_a_backend_every_replica_keeps_the_one_engine(self):
        cfg = {"exe": "component:strata-engine", "gpu": [0, 1], "args": ["--pack", "/p"], "port": 8080, "replicas": 2}
        groups = gpu_groups(cfg)
        with contextlib.redirect_stdout(io.StringIO()):
            self.S.start_replicas(cfg, groups, "/e/primary", False, exe_ref=cfg["exe"])
        self.assertEqual([exe for exe, _ in self.started], ["/e/primary", "/e/primary"])


if __name__ == "__main__":
    unittest.main()
