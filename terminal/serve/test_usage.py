"""serve/test_usage.py - the ledger's "usage" part of token-savings.json (opt-in, "savings": true): every finished
request's tokens by local date, per model, on every API surface; kept across starts, bounded, and its own "start
over".  Strata records no client identity, so usage is per model, not per client.  GET /api/usage reports it.

    python -m unittest serve.test_usage -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import savings as SV  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def noon(day: str) -> float:
    return time.mktime(time.strptime(day + " 12", "%Y-%m-%d %H"))


class Ledger(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / SV.FILE

    def tearDown(self):
        self.tmp.cleanup()

    def ledger(self, model="hy4-flash"):
        return SV.Ledger(self.path, "strata.json", model)

    def test_rows_and_totals(self):
        a = self.ledger()
        now = noon("2026-12-03")
        a.add(1000, 600, 50, now=now)
        a.add(400, 0, 20, now=now)
        b = SV.Ledger(self.path, "strata2.json", "qwen4-35b-a3b")          # (another model, the same file)
        b.add(2000, 1500, 100, now=now)
        r = b.usage("today", now=now)                                       # (b's file holds every model's rows)
        self.assertEqual(r["totals"], {"read": 3400, "cached": 2100, "written": 170, "requests": 3})
        self.assertEqual([(x["model"], x["requests"]) for x in r["rows"]],
                         [("qwen4-35b-a3b", 1), ("hy4-flash", 2)])          # (most tokens first)
        self.assertEqual(r["chart"]["bars"][-1], {"key": "2026-12-03", "tokens": 3570})
        self.assertEqual((r["chart"]["unit"], len(r["chart"]["bars"])), ("day", 7))
        self.assertEqual(r["running"], "qwen4-35b-a3b")

    def test_day_rollover_and_periods(self):
        a = self.ledger()
        a.add(100, 0, 10, now=noon("2026-12-03") - 12 * 3600 + 60)          # 00:01 on the 3rd
        a.add(200, 0, 20, now=noon("2026-12-03") - 12 * 3600 - 60)          # 23:59 on the 2nd
        a.add(400, 0, 40, now=noon("2026-11-20"))
        now = noon("2026-12-03")
        self.assertEqual(a.usage("today", now)["totals"]["read"], 100)
        self.assertEqual(a.usage("7", now)["totals"]["read"], 300)
        self.assertEqual(a.usage("30", now)["totals"]["read"], 700)
        self.assertEqual(a.usage("all", now)["totals"]["read"], 700)
        self.assertEqual(a.usage("nonsense", now)["period"], "today")
        bars = a.usage("7", now)["chart"]["bars"]
        self.assertEqual([b["key"] for b in bars[-2:]], ["2026-12-02", "2026-12-03"])
        self.assertEqual([b["tokens"] for b in bars[-2:]], [220, 110])
        al = a.usage("all", now)["chart"]                                    # 14 days: by day, from the first one
        self.assertEqual((al["unit"], al["bars"][0]["key"], len(al["bars"])), ("day", "2026-11-20", 14))
        self.assertEqual(len(a.usage("30", now)["chart"]["bars"]), 30)

    def test_long_spans_by_month_and_old_days_dropped(self):
        a = self.ledger()
        a.add(5, 0, 5, now=noon("2025-10-01"))
        a.add(1, 0, 1, now=noon("2026-01-15"))
        a.add(2, 0, 2, now=noon("2026-12-03"))
        days = a.doc["usage"]["days"]
        self.assertNotIn("2025-10-01", days)                                 # (more than USAGE_DAYS before the newest)
        self.assertEqual(sorted(days), ["2026-01-15", "2026-12-03"])
        ch = a.usage("all", noon("2026-12-03"))["chart"]
        self.assertEqual((ch["unit"], ch["bars"][0], ch["bars"][-1]["key"]),
                         ("month", {"key": "2026-01", "tokens": 2}, "2026-12"))

    def test_kept_across_starts_and_resets(self):
        a = self.ledger()
        now = noon("2026-12-03")
        a.add(100, 10, 5, now=now)
        b = self.ledger("qwen4-35b-a3b")                                     # (another start, another model)
        b.add(50, 0, 5, now=now)
        rows = b.usage("today", now)["rows"]
        self.assertEqual({(x["model"], x["read"]) for x in rows},
                         {("hy4-flash", 100), ("qwen4-35b-a3b", 50)})
        b.reset()                                                            # (the savings' start over: the usage stays)
        self.assertEqual(self.ledger().usage("today", now)["totals"]["read"], 150)
        c = self.ledger()
        c.add(1_000_000, 0, 0, now=now)
        c.usage_reset()                                                      # (Token usage's: the savings stay)
        self.assertEqual(c.usage("all", now)["totals"]["requests"], 0)
        self.assertIsNone(c.usage("all", now)["first_day"])
        self.assertGreater(c.report()["usd"], 0)
        self.assertEqual(self.ledger().usage("all", now)["totals"]["requests"], 0)

    def test_a_damaged_file_and_the_row_cap(self):
        self.path.write_text(json.dumps({"models": {}, "usage": {"since": 1, "days": {
            "2026-12-03": {"hy4-flash": [1, 0, 1, 1], "bad": [1, "x", 0, 0], "neg": [-1, 0, 0, 1]}, "nope": {}}}}))
        a = self.ledger()
        self.assertEqual(a.doc["usage"]["days"], {"2026-12-03": {"hy4-flash": [1, 0, 1, 1]}})
        day = noon("2026-12-04")
        a.doc["usage"]["days"][SV.local_day(day)] = {f"model{i}": [1, 0, 0, 1] for i in range(SV.USAGE_KEYS_PER_DAY)}
        a.add(1_000_000, 0, 0, now=day)                                     # (a full day: no new usage row, the savings count)
        bucket = a.doc["usage"]["days"][SV.local_day(day)]
        self.assertNotIn("hy4-flash", bucket)
        self.assertEqual(len(bucket), SV.USAGE_KEYS_PER_DAY)
        self.assertGreater(a.report()["usd"], 0)

    def test_concurrent_burst(self):
        a = self.ledger()
        now = noon("2026-12-03")
        ts = [threading.Thread(target=lambda: [a.add(10, 3, 2, now=now) for _ in range(25)]) for _ in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(self.ledger().usage("today", now)["totals"],
                         {"read": 2000, "cached": 600, "written": 400, "requests": 200})


class Page(unittest.TestCase):
    """Every API surface's requests are counted, by model; GET /api/usage reports them (the same opt-in as /api/savings)."""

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

    MSG = [{"role": "user", "content": "hi"}]

    def test_every_surface_is_counted(self):
        s, o = self.req("POST", "/v1/chat/completions", {"model": "m", "messages": self.MSG})
        self.assertEqual(s, 200)
        s, w = self.req("POST", "/v1/messages", {"model": "m", "max_tokens": 50, "messages": self.MSG})
        self.assertEqual(s, 200)
        s, r = self.req("GET", "/api/usage?period=today")
        self.assertEqual(s, 200)
        self.assertEqual(len(r["rows"]), 1)
        self.assertEqual(r["rows"][0]["model"], "hy4-flash")
        w_read = (w["usage"]["input_tokens"] + w["usage"].get("cache_creation_input_tokens", 0)
                  + w["usage"].get("cache_read_input_tokens", 0))    # (#1013: the answer reports the prompt split)
        self.assertEqual((r["rows"][0]["read"], r["rows"][0]["written"]),
                         (o["usage"]["prompt_tokens"] + w_read,
                          o["usage"]["completion_tokens"] + w["usage"]["output_tokens"]))
        self.assertEqual(r["totals"]["requests"], 2)
        self.assertEqual(r["totals"]["cached"], 0)                           # (the mock engine reports no cache reuse)
        self.assertTrue(json.loads((Path(self.tmp.name) / SV.FILE).read_text())["usage"]["days"])

    def test_the_endpoints_need_the_key_when_one_is_set(self):
        self.svc.api_key = "secret"
        s, _ = self.req("POST", "/v1/chat/completions", {"model": "m", "messages": self.MSG},
                        {"x-api-key": "secret"})
        self.assertEqual(s, 200)
        self.assertEqual(self.req("GET", "/api/usage")[0], 401)
        s, r = self.req("GET", "/api/usage", headers={"x-api-key": "secret"})
        self.assertEqual((s, r["totals"]["requests"]), (200, 1))

    def test_off_when_no_ledger(self):
        self.svc.savings = None
        self.assertEqual(self.req("GET", "/api/usage")[0], 404)


if __name__ == "__main__":
    unittest.main()