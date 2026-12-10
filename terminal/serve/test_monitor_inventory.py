"""The optional physical inventory must not change the run-card readings."""
import os
import unittest
from unittest.mock import patch

from serve import telemetry


class FakeNvml:
    def __init__(self, index=0):
        self.index = index

    def count(self):
        return 3

    def ok(self):
        return self.index != 1

    def name(self):
        return f"card {self.index}"

    def read(self):
        return {"util": self.index + 10, "mem_used": 100 + self.index,
                "mem_total": 1000, "temp": 40, "power": 20}


class MonitorInventory(unittest.TestCase):
    def test_device_count_survives_an_inaccessible_handle(self):
        class Library:
            def nvmlInit_v2(self):
                return 0

            def nvmlDeviceGetHandleByIndex_v2(self, index, handle):
                return 4 if index.value == 0 else 0

            def nvmlDeviceGetCount_v2(self, count):
                count._obj.value = 2
                return 0

        with patch.object(telemetry.ctypes, "CDLL", return_value=Library()):
            denied = telemetry._Nvml(0)
            self.assertFalse(denied.ok())
            self.assertEqual(denied.count(), 2)
            self.assertTrue(telemetry._Nvml(1).ok())

    def test_opt_in_preserves_run_readings_and_physical_indices(self):
        with patch.object(telemetry, "_Nvml", FakeNvml), \
             patch.object(telemetry, "monitor_reader", side_effect=lambda i, amd: FakeNvml(i)), \
             patch.object(telemetry.sys, "platform", "linux"), \
             patch.dict(os.environ, {"STRATA_MONITOR_ALL_NVIDIA": "1"}):
            t = telemetry.Telemetry(gpu_index=2)
            try:
                s = t.sample()
                self.assertEqual(t.static["gpu_count"], 1)
                self.assertEqual(t.static["gpu_name"], "card 2")
                self.assertEqual(s["gpu_mem_used"], 102)
                self.assertNotIn("gpus", s)
                self.assertEqual([g["index"] for g in s["other_gpus"]], [0, 1])
                self.assertEqual(s["other_gpus"][0]["mem_used"], 100)
                self.assertIsNone(s["other_gpus"][1]["mem_used"])
            finally:
                t.close()

    def test_default_does_not_enumerate(self):
        with patch.object(telemetry, "monitor_reader", return_value=FakeNvml(0)), \
             patch.dict(os.environ, {}, clear=True):
            t = telemetry.Telemetry()
            try:
                self.assertNotIn("other_gpus", t.sample())
            finally:
                t.close()

    def test_an_amd_run_card_does_not_hide_the_same_nvidia_index(self):
        class FakeAmd:
            ok = staticmethod(lambda: True)
            name = staticmethod(lambda: "AMD card")
            read = staticmethod(lambda: {})

        with patch.object(telemetry, "_Nvml", FakeNvml), \
             patch.object(telemetry, "monitor_reader", return_value=FakeAmd()), \
             patch.object(telemetry.sys, "platform", "linux"), \
             patch.dict(os.environ, {"STRATA_MONITOR_ALL_NVIDIA": "1"}):
            t = telemetry.Telemetry(amd=True)
            try:
                self.assertEqual([g["index"] for g in t.sample()["other_gpus"]], [0, 1, 2])
            finally:
                t.close()

@unittest.skipUnless(__import__("shutil").which("node"), "node is needed for the Monitor code")
class MonitorInventoryUi(unittest.TestCase):
    def test_real_render_function_shows_and_clears_extra_cards(self):
        import json
        import subprocess
        from pathlib import Path
        app = (Path(__file__).parent / "web/app.js").read_text(encoding="utf-8")
        code = app[app.index("function renderOtherGpus("):app.index("function renderMonitor(")]
        harness = '''
const box = {hidden: false, children: [], replaceChildren() { this.children = []; },
             appendChild(x) { this.children.push(x); }};
const $ = () => box;
const document = {createElement: () => ({textContent: '', className: ''})};
const fmt = n => n == null ? '–' : String(n);
const gb = n => n == null ? '–' : String(n / 1073741824);
''' + code + '''
renderOtherGpus({other_gpus: [{index: 4, name: '<GPU>', util: 12, mem_used: 1073741824,
                               mem_total: 2147483648, temp: null, power: 20}]});
const shown = {hidden: box.hidden, rows: box.children.map(x => x.textContent)};
renderOtherGpus({});
process.stdout.write(JSON.stringify({shown, cleared: {hidden: box.hidden, rows: box.children}}));
'''
        result = subprocess.run(["node", "-e", harness], capture_output=True, encoding="utf-8", check=True)
        got = json.loads(result.stdout)
        self.assertFalse(got["shown"]["hidden"])
        self.assertIn("GPU 4 · <GPU> · 12% · 1 / 2 GB · – °C · 20 W", got["shown"]["rows"])
        self.assertEqual(got["cleared"], {"hidden": True, "rows": []})

class MonitorInventoryHttp(unittest.TestCase):
    def test_metrics_exposes_extra_cards_only_when_enabled(self):
        import json
        import urllib.request
        from pathlib import Path
        from serve.frontend import ChatTemplate
        from serve.server import ByteTokenizer, MockEngine, Service, serve
        template = Path(__file__).parent / "chat_template.jinja"
        with patch.object(telemetry, "_Nvml", FakeNvml), \
             patch.object(telemetry, "monitor_reader", side_effect=lambda i, amd: FakeNvml(i)), \
             patch.object(telemetry.sys, "platform", "linux"):
            for enabled in (False, True):
                env = {"STRATA_MONITOR_ALL_NVIDIA": "1"} if enabled else {}
                with patch.dict(os.environ, env, clear=True):
                    tok = ByteTokenizer()
                    svc = Service(MockEngine(tok, "hello", max_context=4096), tok, ChatTemplate(template))
                    httpd = serve(svc, port=0)
                    try:
                        # Make the HTTP snapshot deterministic without waiting for a sampling interval.
                        with svc.telemetry.lock:
                            svc.telemetry.now = svc.telemetry.sample()
                        with urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_address[1]}/metrics", timeout=5) as r:
                            result = json.load(r)
                        self.assertEqual(result["hardware_static"]["gpu_count"], 1)
                        self.assertEqual(result["hardware"]["gpu_mem_used"], 100)
                        if enabled:
                            self.assertEqual([x["index"] for x in result["hardware"]["other_gpus"]], [1, 2])
                        else:
                            self.assertNotIn("other_gpus", result["hardware"])
                    finally:
                        httpd.shutdown()
                        httpd.server_close()
                        svc.telemetry.close()
