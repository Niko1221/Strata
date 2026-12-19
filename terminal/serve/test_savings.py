"""serve/test_savings.py - the token-savings ledger (opt-in, "savings": true): each request's tokens counted per model
(new prompt, prompt reused from the cache, output), kept across starts, and priced at the model's own developer API -
against the mock engine, no GPU.

    python -m unittest serve.test_savings -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import savings as SV  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class Prices(unittest.TestCase):
    def test_references(self):
        # (the table covers Strata's models only, each at its developer's own published price)
        q4 = SV.reference("qwen4-35b-a3b") or {}
        self.assertEqual((q4.get("api"), q4.get("input"), q4.get("cached"), q4.get("output")),
                         ("Qwen Cloud", 0.06, 0.003, 0.36))
        for name in ("Qwen4-35B-A3B", "qwen4_35b_a3b"):
            self.assertEqual((SV.reference(name) or {}).get("input"), 0.06, name)
        for name in ("Qwen3.8-Flash-Next", "qwen3.8-flash", "qwen3.8-flash_next"):
            q = SV.reference(name) or {}
            self.assertEqual((q.get("api"), q.get("input"), q.get("cached"), q.get("output")),
                             ("Qwen Cloud", 0.15, 0.016, 0.47), name)
        hy = SV.reference("hy4-flash") or {}
        self.assertEqual((hy.get("api"), hy.get("input"), hy.get("cached"), hy.get("output")),
                         ("Tencent", 0.07, 0.003, 0.281))
        for name in ("Hy4-Flash", "tencent/Hy4-flash", "hy4_flash", "Hy4-Flash-Strata"):
            self.assertEqual((SV.reference(name) or {}).get("api"), "Tencent", name)
        ink = SV.reference("Inkling-2-Mini") or {}
        self.assertEqual((ink.get("api"), ink.get("input"), ink.get("cached"), ink.get("output")),
                         ("Thinking Machines", 0.15, 0.015, 0.50))
        for name in ("why4-flash", "hy4", "qwen3.6-35b-a3b", "Ornith-1.5-35B-A3B", "", None):
            self.assertIsNone(SV.reference(name), name)       # (no published price: counted in tokens only)

    def test_cost(self):
        t = {"input": 1_000_000, "cached": 10_000_000, "output": 1_000_000, "requests": 1}
        c = SV.cost(t, SV.reference("qwen4-35b-a3b"))
        self.assertIsNotNone(c)
        self.assertAlmostEqual(c, 0.06 + 0.03 + 0.36)
        self.assertIsNone(SV.cost(t, None))


class Counting(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / SV.FILE

    def tearDown(self):
        self.tmp.cleanup()

    def test_kept_across_starts_and_per_model(self):
        a = SV.Ledger(self.path, "strata-hy4.json", "hy4-flash")
        a.add(1_000_000, 400_000, 100_000)
        self.assertAlmostEqual(a.summary()["usd"], 0.6 * 0.07 + 0.4 * 0.003 + 0.1 * 0.281, places=6)
        b = SV.Ledger(self.path, "strata-qwen4.json", "qwen4-35b-a3b")       # (another model starts)
        self.assertEqual(b.summary()["start_usd"], 0.0)
        b.add(2_000_000, 1_000_000, 100_000)
        q4 = 1 * 0.06 + 1 * 0.003 + 0.1 * 0.36
        r = b.report()
        self.assertAlmostEqual(r["usd"], a.summary()["usd"] + q4, places=6)
        self.assertEqual([m["key"] for m in r["models"]], ["strata-qwen4.json", "strata-hy4.json"])  # (running first)
        self.assertEqual(r["models"][1]["tokens"], {"input": 600_000, "cached": 400_000, "output": 100_000,
                                                    "requests": 1})
        self.assertAlmostEqual(r["start"]["usd"], q4, places=6)
        self.assertEqual({p["model"] for p in r["prices"]}, {"hy4-flash", "qwen4-35b-a3b"})

    def test_reused_never_above_the_prompt_and_unknown_models(self):
        q = SV.Ledger(self.path, "x.json", "qwen3.6-35b-a3b")               # (no published price: tokens only)
        q.add(100, 500, 10)
        self.assertEqual(q.report()["models"][0]["tokens"]["cached"], 100)
        self.assertEqual(q.summary(), {"usd": 0.0, "start_usd": 0.0, "priced": False})

    def test_reset(self):
        a = SV.Ledger(self.path, "strata-hy4.json", "hy4-flash")
        a.add(1_000_000, 0, 0)
        a.set_price("hy4-flash", {"input": 1, "cached": 0.1, "output": 2})
        a.reset()
        b = SV.Ledger(self.path, "strata-hy4.json", "hy4-flash")
        self.assertEqual(b.summary()["usd"], 0.0)
        self.assertIsNotNone(b.ref)
        self.assertEqual(b.ref["input"], 1.0)                              # (the file's prices stay)

    def test_own_prices_count_every_total_again(self):
        a = SV.Ledger(self.path, "strata-hy4.json", "hy4-flash")
        a.add(1_000_000, 0, 1_000_000)
        self.assertAlmostEqual(a.summary()["usd"], 0.07 + 0.281, places=6)
        a.set_price("hy4-flash", {"input": 0.30, "cached": 0.006, "output": 1.20})
        self.assertAlmostEqual(a.summary()["usd"], 1.50, places=6)
        p = SV.Ledger(self.path, "strata-hy4.json", "hy4-flash").price_list()[0]   # (kept in the file)
        self.assertEqual((p["custom"], p["input"], p["default"]["input"]), (True, 0.30, 0.07))
        a.set_price("hy4-flash", None)                                       # (back to the built-in ones)
        self.assertAlmostEqual(a.summary()["usd"], 0.351, places=6)
        # a model without a built-in price can get one; nonsense is refused with nothing changed
        q = SV.Ledger(self.path, "strata-q36.json", "qwen3.6-35b-a3b")
        q.add(2_000_000, 0, 0)
        q.set_price("qwen3.6-35b-a3b", {"input": 0.5, "cached": 0.05, "output": 1})
        self.assertAlmostEqual(q.report()["start"]["usd"], 1.0, places=6)
        for bad in ({"input": -1, "cached": 0, "output": 0}, {"input": "1", "cached": 0, "output": 0},
                    {"input": 1}, {"cached": 0, "output": 0}):
            with self.assertRaises(ValueError, msg=bad):
                a.set_price("hy4-flash", bad)
        self.assertFalse(a.price_list()[0]["custom"])


class LedgerPath(unittest.TestCase):
    def test_default_is_beside_the_config(self):
        self.assertEqual(SV.ledger_path(Path("/a/b/strata-hy4.json"), {}), Path("/a/b") / SV.FILE)

    def test_env_names_the_file_and_off_keeps_none(self):
        self.assertEqual(SV.ledger_path(Path("/a/b/s.json"), {"STRATA_SAVINGS_PATH": "/w/s.json"}), Path("/w/s.json"))
        for v in ("off", "OFF", "none", "0"):
            self.assertIsNone(SV.ledger_path(Path("/a/b/s.json"), {"STRATA_SAVINGS_PATH": v}))

    def test_a_failed_save_is_logged_once(self):
        import io
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as d:
            led = SV.Ledger(Path(d) / "no-such-folder" / SV.FILE, "k.json", "hy4-flash")
            out = io.StringIO()
            with redirect_stdout(out):
                for _ in range(3):
                    led.add(10, 0, 5)
            self.assertEqual(out.getvalue().count("could not save"), 1)


class Page(unittest.TestCase):
    """A request through the server is counted; /metrics carries the summary, /api/savings the breakdown."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nhello", max_context=32768), tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="hy4-flash")
        self.tmp = tempfile.TemporaryDirectory()
        self.svc.savings = SV.Ledger(Path(self.tmp.name) / SV.FILE, "strata-hy4.json", "hy4-flash")
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def req(self, method, path, body=None, headers=None):
        h = {"Content-Type": "application/json"} if body is not None else {}
        h.update(headers or {})
        r = urllib.request.Request(self.base + path, method=method, headers=h,
                                   data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_a_request_is_counted(self):
        s, b = self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(s, 200)
        s, r = self.req("GET", "/api/savings")
        t = r["models"][0]["tokens"]
        self.assertEqual((t["requests"], t["input"], t["output"]),
                         (1, b["usage"]["prompt_tokens"], b["usage"]["completion_tokens"]))
        self.assertGreater(r["usd"], 0)
        s, m = self.req("GET", "/metrics")
        self.assertEqual((m["savings"]["usd"], m["savings"]["priced"]), (r["usd"], True))
        self.assertTrue(json.loads((Path(self.tmp.name) / SV.FILE).read_text())["models"]["strata-hy4.json"])

    def test_the_endpoints_need_the_key_when_one_is_set(self):
        self.svc.api_key = "secret"
        s, _ = self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                        {"x-api-key": "secret"})
        self.assertEqual(s, 200)
        self.assertEqual(self.req("GET", "/api/savings")[0], 401)
        self.assertEqual(self.req("GET", "/api/usage")[0], 401)
        s, r = self.req("GET", "/api/savings", headers={"x-api-key": "secret"})
        self.assertEqual((s, r["models"][0]["tokens"]["requests"]), (200, 1))


class OffByDefault(unittest.TestCase):
    """Opt-in: without "savings" in the config nothing is counted, written or served - the default path is unchanged."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "hello", max_context=4096), tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_no_ledger_no_endpoints(self):
        req = urllib.request.Request(self.base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode())
        with urllib.request.urlopen(req, timeout=10) as r:
            self.assertEqual(r.status, 200)
        for path in ("/api/savings", "/api/usage"):
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(self.base + path, timeout=10)
            self.assertEqual(e.exception.code, 404, path)
            e.exception.close()
        with urllib.request.urlopen(self.base + "/metrics", timeout=10) as r:
            self.assertNotIn("savings", json.loads(r.read()))


if __name__ == "__main__":
    unittest.main()