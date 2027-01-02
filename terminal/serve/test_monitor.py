"""Request inspection through HTTP; no native model or GPU is required."""
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineDied, MockEngine, Service, serve


class ReloadableEngine(MockEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.running, self.unloaded = True, False

    def alive(self):
        return self.running

    def unload(self):
        self.running, self.unloaded = False, True

    def restart(self):
        self.running, self.unloaded = True, False


class MonitorOff(unittest.TestCase):
    """#332 is opt-in: by default no prompt or answer is kept, and the monitor's endpoints do not exist."""

    def test_off_by_default(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "Hello.", max_context=4096), tok,
                      ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            req = urllib.request.Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"messages": [{"role": "user", "content": "secret"}]}).encode())
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(r.status, 200)
            self.assertEqual(len(svc.api_requests), 0)
            for path in ("/api/requests", "/api-monitor"):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    urllib.request.urlopen(base + path, timeout=10)
                self.assertEqual(e.exception.code, 404, path)
                e.exception.close()
        finally:
            httpd.shutdown()
            httpd.server_close()


class Monitor(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = ReloadableEngine(self.tok, "Thought.</think>\nHello <script>alert(1)</script>.", max_context=16384)
        self.svc = Service(self.engine, self.tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.svc.api_monitor = True                       # opt-in ("api_monitor": true / --api-monitor)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            raw = response.read().decode()
            return response.status, json.loads(raw) if "application/json" in response.headers.get("Content-Type", "") else raw

    def chat(self, api="openai", **kwargs):
        # Anthropic thinks only when asked (#278): "thinking" there, reasoning_effort for OpenAI
        think = {"thinking": {"type": "enabled", "budget_tokens": 1024}} if api == "anthropic" else             {"reasoning_effort": "low"}
        return self.request("/v1/messages" if api == "anthropic" else "/v1/chat/completions",
                            {"messages": [{"role": "user", "content": "Say hello."}],
                             "max_tokens": 256, **think, **kwargs})

    def settled(self, count=1, state="completed"):
        """The handler writes a request's final state in its `finally`, after the reply has gone out, so a client that reads the history the
        moment its reply arrives can see the request one step short of done. Wait (up to 5 s) until `count` records are in `state`."""
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            records = list(self.svc.api_requests)
            if len(records) >= count and all(r["state"] == state for r in records[-count:]):
                return
            time.sleep(0.005)

    def latest(self):
        summary = self.request("/api/requests")[1]["requests"][0]
        return self.request("/api/requests?id=" + summary["id"])[1]

    def test_a_request_is_completed_a_moment_after_its_reply(self):
        """The state is written in the handler's `finally`, after the reply has gone out. With that step held for 0.3 s the history
        read the moment the reply arrives still says the request is not done; `settled()` waits it out (the full suite's load did
        this by chance: test_queue_wait_and_loading_are_attributed_separately failed once in 1532 runs)."""
        real = self.svc.drop_embeddings

        def slow_drop():
            time.sleep(0.3)
            real()
        with mock.patch.object(self.svc, "drop_embeddings", side_effect=slow_drop):
            self.assertEqual(self.chat()[0], 200)
            self.assertNotEqual(self.latest()["state"], "completed")
            self.settled()
            self.assertEqual(self.latest()["state"], "completed")

    def test_output_and_reasoning_for_both_dialects_and_stream_modes(self):
        for api in ("openai", "anthropic"):
            for stream in (False, True):
                with self.subTest(api=api, stream=stream):
                    code, reply = self.chat(api, stream=stream)
                    self.assertEqual(code, 200)
                    self.settled()
                    record = self.latest()
                    self.assertEqual(record["state"], "completed")
                    self.assertEqual(record["http_status"], 200)
                    self.assertIn("Say hello.", record["input"])
                    self.assertIn("<script>alert(1)</script>", record["output"])
                    self.assertIn("Thought.", record["reasoning"])
                    self.assertGreater(record["usage"].get("completion_tokens", record["usage"].get("output_tokens", 0)), 0)
                    self.assertGreaterEqual(record["wallclock_s"], record["first_token_s"])
                    self.assertNotIn("_clock", record)
                    if not stream:
                        self.assertEqual(json.loads(record["response"]), reply)
                    else:
                        self.assertNotIn("response", record)

    def test_legacy_completions_capture_output_and_usage(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                code, reply = self.request("/v1/completions", {
                    "prompt": "raw prompt", "max_tokens": 128, "enable_thinking": False, "stream": stream})
                self.assertEqual(code, 200)
                if stream:
                    chunks = [json.loads(line[6:]) for line in reply.splitlines() if line.startswith("data: {")]
                    text = "".join(c["choices"][0]["text"] for c in chunks)
                    usage = chunks[-1]["usage"]
                else:
                    text, usage = reply["choices"][0]["text"], reply["usage"]
                record = self.latest()
                self.assertTrue(text)
                self.assertEqual(record["output"], text)
                self.assertEqual(record["usage"], usage)

    def test_error_and_engine_death_are_not_successes(self):
        # a request the server refuses is an error record: the strict mode (fit_max_tokens off) refuses a max_tokens
        # that overshoots the context, the default shortens it (serve/test_server.py MaxTokens)
        self.svc.fit_max_tokens = False
        self.assertEqual(self.chat(max_tokens=20000)[0], 400)
        self.svc.fit_max_tokens = True
        self.settled(state="error")
        self.assertEqual(self.latest()["state"], "error")
        for api in ("openai", "anthropic"):
            for stream in (False, True):
                with self.subTest(api=api, stream=stream), mock.patch.object(self.engine, "generate", side_effect=EngineDied("stopped")):
                    self.chat(api, stream=stream)
                    self.settled(state="error")
                    record = self.latest()
                    self.assertEqual(record["state"], "error")
                    self.assertIn("stopped", record["error"]["message"])
                    self.assertEqual(record["output"], "")
                    self.assertNotIn("timings", record)

    def test_history_is_authorized_and_does_not_capture_headers(self):
        self.svc.api_key = "secret"
        auth = {"Authorization": "Bearer secret"}
        self.assertEqual(self.request("/api/requests")[0], 401)
        self.assertEqual(self.request("/api/requests?id=missing")[0], 401)
        self.assertEqual(len(self.svc.api_requests), 0)
        self.assertEqual(self.request("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}, auth)[0], 200)
        summary = self.request("/api/requests", headers=auth)[1]["requests"][0]
        self.assertNotIn("input", summary)
        self.assertNotIn("output", summary)
        self.assertEqual(self.request("/api/requests?id=" + summary["id"])[0], 401)
        detail = self.request("/api/requests?id=" + summary["id"], headers=auth)[1]
        self.assertNotIn("secret", json.dumps(detail))

    def test_capture_is_bounded_and_eviction_returns_404(self):
        huge = "x" * 262200
        first = self.svc.begin_request("/v1/chat/completions", {"messages": [{"content": huge}]})
        self.assertEqual(len(first["input"]), 262144)
        self.assertTrue(first["input_truncated"])
        for _ in range(100):
            self.svc.begin_request("/v1/chat/completions", {"messages": []})
        self.assertEqual(len(self.request("/api/requests")[1]["requests"]), 100)
        self.assertEqual(self.request("/api/requests?id=" + first["id"])[0], 404)
        # Exercise output capture without making a mock engine emit 262K tokens.
        handler = object.__new__(self.httpd.RequestHandlerClass)
        handler.record = self.svc.api_requests[-1]
        chunk = {"choices": [{"delta": {"content": huge, "reasoning_content": huge}}]}
        list(handler._capture((item for item in [chunk]), "openai"))
        for field in ("output", "reasoning"):
            self.assertEqual(len(handler.record[field]), 262144)
            self.assertTrue(handler.record[field + "_truncated"])

    def test_queue_wait_and_loading_are_attributed_separately(self):
        self.engine.unload()
        entered, release = threading.Event(), threading.Event()
        original = self.engine.restart
        def restart():
            entered.set()
            self.assertTrue(release.wait(5))
            original()
        with mock.patch.object(self.engine, "restart", side_effect=restart), ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.chat)
            self.assertTrue(entered.wait(5))
            second = pool.submit(self.chat)
            deadline = time.monotonic() + 5
            while len(self.svc.api_requests) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(self.svc.api_requests), 2)
            history = self.request("/api/requests")[1]
            self.assertEqual({r["state"] for r in history["requests"]}, {"queued", "loading"})
            self.assertFalse(history["loaded"])
            self.assertTrue(history["auto_load"])
            time.sleep(0.03)
            release.set()
            self.assertEqual(first.result()[0], 200)
            self.assertEqual(second.result()[0], 200)
        self.settled(2)
        records = list(self.svc.api_requests)
        self.assertGreater(records[0]["load_s"], 0.02)
        self.assertGreater(records[1]["queue_s"], 0.02)
        self.assertLess(records[1]["load_s"], records[0]["load_s"])
        self.assertTrue(all(r["state"] == "completed" for r in records))

    def test_page_and_relative_assets_are_served(self):
        code, html = self.request("/api-monitor")
        self.assertEqual(code, 200)
        self.assertIn('src="/web/monitor.js"', html)
        code, script = self.request("/web/monitor.js")
        self.assertEqual(code, 200)
        self.assertIn("textContent", script)
        self.assertNotIn("innerHTML", script)
        self.assertEqual(self.request("/web/../server.py")[0], 404)


class ConversationCacheCard(unittest.TestCase):
    """#596: /metrics' "conversation_cache": the parked conversations from the engine's log lines, the budget and
    slots from its INFO line, and how much of the prompts the cache gave back."""

    PARK = ("strata serve: conversation cache: parked 5000 tokens in 12.0 ms; parked=1 bytes=104857600 evictions=0 "
            "snapshot_bytes=104857600 reused_kv_bytes=0\n")
    RESTORE = "strata serve: conversation cache: restored 4000 tokens (exact) in 30.0 ms; parked=2 bytes=209715200\n"

    def test_the_log(self):
        from serve.server import ConvCacheLog
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_text("an earlier run\n" + self.PARK, encoding="utf-8")
            start = log.stat().st_size                 # this run starts here: the earlier run's park is not counted
            c = ConvCacheLog()
            self.assertEqual(c.poll(str(log), start)["parked"], 0)
            with open(log, "a", encoding="utf-8") as f:
                f.write("strata serve: something else\n" + self.PARK + self.RESTORE + "strata serve: conversation ca")
            st = c.poll(str(log), start)
            self.assertEqual((st["parked"], st["bytes"], st["parks"], st["restores"]), (2, 209715200, 1, 1))
            self.assertEqual((st["last_event"], st["last_tokens"]), ("restored", 4000))
            with open(log, "a", encoding="utf-8") as f:   # the cut line is read once it is whole
                f.write("che: dropped 1 superseded copy of this conversation; parked=1\n")
            self.assertEqual(c.poll(str(log), start)["parked"], 1)
            self.assertEqual(c.poll(str(log), log.stat().st_size)["parked"], 0)   # the engine started again
            self.assertEqual(c.poll(None, None)["parked"], 0)

    SKIPS = [
        "strata serve: conversation cache: skip parking (12 tokens, below the 512 minimum ...)\n",
        "strata serve: conversation cache: skip parking (snapshot 9000 MiB exceeds available budget)\n",
        "strata serve: conversation cache: skip parking (physical RAM admission; need 4000 MiB plus 2560 MiB floor, "
        "MemAvailable 5000 MiB; evicted 4, 0 still parked)\n",
        "strata serve: conversation cache: skip parking (physical RAM admission; need 4000 MiB plus 2560 MiB floor, "
        "MemAvailable 5000 MiB; evicted 1, 3 still parked; the last eviction gave no memory back, so the rest stay parked)\n",
        "strata serve: conversation cache: skip parking (RAM floor after capture: 2560 MiB needed, MemAvailable 2000 MiB)\n",
        "strata serve: conversation cache: allocation failed; skip parking\n",
        "strata serve: conversation cache: allocation failed; skip parking slot 2\n",
        "strata serve: conversation cache: skip parking (stage CUDA1: invalid session running-state targets)\n",
        "strata serve: conversation cache: skip parking (conversation snapshot: invalid live token/image metadata)\n",
        "strata serve: conversation cache: skipped 5000 tokens in 3.0 ms; parked=0 bytes=0 evictions=2 snapshot_bytes=1 "
        "reused_kv_bytes=0\n",
    ]

    def test_refused_parks_by_reason(self):
        """#6081: every refusal the engine logs is counted once, under a stable reason; a poll that reads nothing new
        counts nothing; another start of the engine starts at zero."""
        from serve.server import ConvCacheLog
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_text("", encoding="utf-8")
            c = ConvCacheLog()
            self.assertEqual((c.poll(str(log), 0)["refused"], c.poll(str(log), 0)["refused_total"]), ({}, 0))
            with open(log, "a", encoding="utf-8") as f:
                f.write("".join(self.SKIPS) + self.PARK)
            st = c.poll(str(log), 0)
            self.assertEqual(st["refused"], {"short": 1, "budget": 1, "ram_floor": 1, "ram_no_progress": 1,
                                             "ram_after_capture": 1, "alloc": 2, "estimate": 2, "put": 1})
            self.assertEqual((st["refused_total"], st["parks"], st["last_refused"]), (10, 1, "put"))
            st["refused"]["budget"] = 99                    # the caller's copy
            again = c.poll(str(log), 0)
            self.assertEqual((again["refused"]["budget"], again["refused_total"]), (1, 10))   # nothing new: nothing counted
            start = log.stat().st_size
            with open(log, "a", encoding="utf-8") as f:
                f.write(self.SKIPS[1])
            self.assertEqual(c.poll(str(log), start)["refused"], {"budget": 1})   # the engine started again

    def test_prometheus_counts_the_cache(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "Hello.", max_context=4096)
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_text(self.PARK + "".join(self.SKIPS[1:3]), encoding="utf-8")
            engine.log_path, engine.log_start = str(log), 0
            text = svc.prometheus()
        self.assertIn('strata:conversation_cache_refused_total{reason="budget"} 1\n', text)
        self.assertIn('strata:conversation_cache_refused_total{reason="ram_floor"} 1\n', text)
        self.assertIn("strata:conversation_cache_parks_total 1\n", text)
        self.assertIn("# TYPE strata:conversation_cache_refused_total counter\n", text)
        self.assertEqual(text.count("# TYPE strata:conversation_cache_refused_total"), 1)

    def test_metrics(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "Thought.</think>\nHello.", max_context=4096)
        engine.info = {"conversation_cache_mib": 8192, "conversation_cache_slots": 4}
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                c = json.loads(r.read())["conversation_cache"]
            self.assertEqual((c["enabled"], c["budget_mib"], c["slots"], c["parked"], c["requests"]),
                             (True, 8192, 4, 0, 0))
            req = urllib.request.Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode())
            with urllib.request.urlopen(req, timeout=10) as r:
                r.read()
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                m = json.loads(r.read())
            c = m["conversation_cache"]
            self.assertEqual(c["requests"], 1)
            self.assertNotIn("replica", m["requests"][0])               # one engine: no replica key in its history
            self.assertGreater(c["last_prompt"], 0)
            engine.info = {}
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                self.assertFalse(json.loads(r.read())["conversation_cache"]["enabled"])   # off: the reuse lines only
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_the_card_is_on_the_page(self):
        web = Path(__file__).parent / "web"
        html, js = (web / "index.html").read_text(encoding="utf-8"), (web / "app.js").read_text(encoding="utf-8")
        for el in ("cc-card", "cc-slots-text", "cc-mem-text", "cc-facts", "cc-note"):
            self.assertIn(f'id="{el}"', html)
            self.assertIn(f'"{el}"', js)

    def test_ssd_metrics_follow_engine_spill_log(self):
        import tempfile

        prefix = "strata serve: conversation cache: "
        disk_keys = ("disk_on", "disk_cap_mib", "disk_files", "disk_mib", "disk_writes", "disk_reads")
        tok = ByteTokenizer()
        engine = MockEngine(tok, "Hello.", max_context=4096)
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_text(prefix + "SSD tier in /test/spill, cache, up to 51200 MiB, "
                           "1 folder of other models or ended engines removed, "
                           "kept across restarts: 2 conversations adopted from the last run, 19 MiB\n", encoding="utf-8")
            engine.log_path, engine.log_start = str(log), 0
            httpd = serve(svc, port=0)
            url = f"http://127.0.0.1:{httpd.server_address[1]}/metrics"

            def cache():
                with urllib.request.urlopen(url, timeout=10) as r:
                    return json.loads(r.read())["conversation_cache"]

            try:
                data = cache()
                self.assertTrue(data["enabled"])
                self.assertEqual(tuple(data[k] for k in disk_keys), (True, 51200, 2, 19, 0, 0))
                with log.open("a", encoding="utf-8") as f:
                    f.write(prefix + "spilled 154455 tokens to the SSD tier (evicted from RAM, written in the background) "
                            "in 619.9 ms; on SSD 3, 2208 MiB\n")
                data = cache()
                self.assertEqual(tuple(data[k] for k in disk_keys), (True, 51200, 3, 2208, 1, 0))
                with log.open("a", encoding="utf-8") as f:
                    f.write(prefix + "could not read 7 tokens back from the SSD tier (stale entry); the prompt is read again\n")
                    f.write(prefix + "could not spill 12 tokens to the SSD tier (the RAM floor after the capture): out of memory\n")
                    f.write(self.PARK)
                    f.write(prefix + "read 154455 tokens back from the SSD tier in 41.5 ms "
                            "(this prompt starts with 154455 of them); on SSD 2, 19 MiB\n")
                for _ in range(2):
                    data = cache()
                    self.assertEqual(tuple(data[k] for k in disk_keys), (True, 51200, 2, 19, 1, 1))
                    self.assertEqual((data["parked"], data["bytes"], data["parks"], data["restores"]), (1, 104857600, 1, 0))
                engine.log_start = log.stat().st_size
                with log.open("a", encoding="utf-8") as f:
                    f.write(prefix + "no SSD tier: disk tier disabled\n")
                data = cache()
                self.assertEqual(tuple(data[k] for k in disk_keys), (False, 0, 0, 0, 0, 0))
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_ssd_log_accepts_a_temporary_tier_and_synchronous_write(self):
        import tempfile
        from serve.server import ConvCacheLog

        prefix = "strata serve: conversation cache: "
        write = prefix + "spilled 4096 tokens to the SSD tier (the RAM floor after the capture) in 4.0 ms; on SSD 1, 21 MiB\n"
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_text(prefix + "SSD tier in /test/spill, up to 1024 MiB, 2 folders of ended engines removed\n"
                           + write, encoding="utf-8", newline="\n")
            c = ConvCacheLog()
            keys = ("disk_on", "disk_cap_mib", "disk_files", "disk_mib", "disk_writes")
            st = c.poll(str(log), 0)
            self.assertEqual(tuple(st[k] for k in keys), (True, 1024, 1, 21, 1))
            st = c.poll(str(log), log.stat().st_size - len(write))  # observable even when startup is outside the log window
            self.assertEqual(tuple(st[k] for k in keys), (True, 0, 1, 21, 1))


class ExpertsInVramBar(unittest.TestCase):
    """#10010: the web Monitor's "Experts in VRAM" bar filled by cache bytes / card memory (71%) while `strata monitor` and the row
    text count experts (9,335 of 10,240 = 91%).  The bar is expert_slots / experts; the byte share only when the count is missing."""

    def source(self):
        import re
        js = (Path(__file__).parent / "web" / "app.js").read_text(encoding="utf-8")
        fn = re.search(r"^function expertsInVramPct\(eng, hw\) \{.*?^\}", js, re.S | re.M)
        self.assertIsNotNone(fn)
        self.assertIn('$("slots-bar").style.width = `${expertsInVramPct(eng, hw)}%`;', js)
        return fn.group(0)

    def test_missing_expert_cache_size(self):
        import shutil
        import subprocess
        from serve.server import StrataEngine

        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        engine = StrataEngine.__new__(StrataEngine)
        engine.info = {}
        engine._update_info("INFO expert_slots=2247 engine_kind=ds4 cpu_experts=13113 ram_experts=13113 engine=ds4-0.1")
        js = (Path(__file__).parent / "web" / "app.js").read_text(encoding="utf-8")
        formats = js[js.index("const numberFormats"):js.index("\n", js.index("const gb ="))]
        row = js[js.index("\n", js.index("  renderContext(live, eng, last, on);")):js.index('  $("ram-text").textContent')]
        script = formats + "\n" + self.source() + """
const hw = {gpu_mem_used: 40544940032};
const slots = {}, bar = {style: {}};
const $ = id => id === "slots-text" ? slots : bar;
function render(eng) {
""" + row + """
  return [slots.textContent, bar.style.width];
}
const info = """ + json.dumps(engine.info) + """;
console.log(JSON.stringify([render(info), render({...info, expert_cache_mib: 0}),
                            render({...info, expert_cache_mib: 1536, experts: 4494}),
                            render({...info, cpu_experts: 0})]));
"""
        out = subprocess.run([node, "-e", script], capture_output=True, encoding="utf-8", timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        missing, zero, known, resident = json.loads(out.stdout)
        self.assertNotIn("GB", missing[0])
        self.assertEqual("".join(c for c in missing[0] if c.isdecimal()), "2247")
        self.assertAlmostEqual(float(missing[1][:-1]), 14.63, places=2)
        self.assertTrue(zero[0].endswith(" GB"))
        self.assertEqual("".join(c for c in zero[0] if c.isdecimal()), "224700")
        self.assertEqual("".join(c for c in known[0] if c.isdecimal()), "224715")
        self.assertEqual(known[1], "50%")
        self.assertEqual(resident[1], "100%")

    def test_the_bar_counts_experts(self):
        import shutil
        import subprocess
        fn = self.source()
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        cases = [({"expert_slots": 9335, "experts": 10240, "expert_cache_mib": 17336}, {"gpu_mem_total": 25753026560}, 91.2),
                 ({"expert_cache_mib": 12288}, {"gpu_mem_total": 24 * 1024 ** 3}, 50.0),
                 ({"expert_slots": 0, "experts": 0}, {}, 0.0),
                 ({"expert_slots": 12000, "experts": 10240}, {}, 100.0)]
        script = fn + "\nconst cases = " + json.dumps([[e, h] for e, h, _ in cases]) + ";\nconsole.log(JSON.stringify(cases.map(([e, h]) => expertsInVramPct(e, h))));"
        out = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        for got, (_, _, want) in zip(json.loads(out.stdout), cases):
            self.assertAlmostEqual(got, want, places=1)


if __name__ == "__main__":
    unittest.main()
