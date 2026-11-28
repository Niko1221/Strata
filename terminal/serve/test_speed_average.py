"""The run average of the speed cards (community patch: keinebenutzer/STRATA-average-patch, MIT, made against v0.1.55 c62d5e3a; ported by hand onto rc1).

serve/web/app.js (the Monitor tab's Decode and Prefill cards), serve/web/monitor.js and monitor.html (the API monitor page) and strata_cli/overview.py (the Terminal
Overview) show, when the server is idle, the token-weighted average of the run instead of the last request's speed. Live values stay live. This file runs the
browser code the way a page would (a few lines of node, no browser, no network) and checks that what was added is display only."""
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"
NODE = shutil.which("node")


def run_node(source: str) -> object:
    done = subprocess.run([NODE, "-e", source], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)   # node writes UTF-8; the locale code page (cp1252, cp932 ...) is not what it speaks
    return json.loads(done.stdout)


def function_source(text: str, name: str) -> str:
    """One top-level function of a browser script, by its opening line to its closing brace in column 0."""
    start = text.index(f"function {name}(")
    end = text.index("\n}\n", start) + 3
    return text[start:end]


def cards_block(text: str) -> str:
    """prefillOf + monitorRates + the lines of renderMonitor that fill the Decode and Prefill cards."""
    p_start = text.index("const prefillOf =")
    p_end = text.index("function speedRange(", p_start)
    rates = function_source(text, "monitorRates")
    start = text.index("  const {speed, prefill, speedLabel, prefillLabel} = monitorRates")
    return text[p_start:p_end] + "\n" + rates + "\n" + text[start:text.index('  spark("sp-speed"', start)]


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class MonitorTab(unittest.TestCase):
    """serve/web/app.js: the two cards, run with stand-ins for the page's helpers."""

    def cards(self, live, last, totals):
        src = (WEB / "app.js").read_text(encoding="utf-8")
        p_start = src.index("const prefillOf =")
        p_end = src.index("function speedRange(", p_start)
        rates = function_source(src, "monitorRates")
        call_start = src.index("  const {speed, prefill, speedLabel, prefillLabel} = monitorRates")
        call_block = src[call_start:src.index('  spark("sp-speed"', call_start)]
        script = ("const calls = []; const setMetric = (...a) => calls.push(a); const fmt = (n, d = 0) => Number(n).toFixed(d);\n"
                  + src[p_start:p_end] + "\n" + rates + "\n"
                  + f"function run(live, last, totals) {{\n{call_block}\n}}\nrun({json.dumps(live)}, {json.dumps(last)}, {json.dumps(totals)});\nconsole.log(JSON.stringify(calls));")
        calls = run_node(script)
        return {c[0]: (c[1], c[3]) for c in calls}

    TOTALS = {"requests": 12, "prompt_tokens": 90000, "reused": 5000, "output_tokens": 40000, "prompt_ms": 120000.0, "decode_ms": 1000000.0}
    LAST = {"output_tokens": 100, "decode_tok_s": 50.5, "prompt_ms": 2000.0, "prompt_tokens": 1000, "reused": 0}

    def test_idle_shows_the_run_average_for_both_cards(self):
        cards = self.cards({"state": "idle"}, self.LAST, self.TOTALS)
        self.assertEqual(cards["speed"], ("40.0", "Decode · run average"))
        self.assertEqual(cards["prefill"], ("708", "Prefill · run average"), "(90000 - 5000 reused) tokens in 120 s")

    def test_live_values_stay_live(self):
        self.assertEqual(self.cards({"state": "generating", "tok_s": 31.5, "prefill_tok_s_mean": 600}, self.LAST, self.TOTALS)["speed"], ("31.5", "Decode now"))
        self.assertEqual(self.cards({"state": "generating", "tok_s": 31.5, "prefill_tok_s_mean": 600}, self.LAST, self.TOTALS)["prefill"], ("600", "Prefill this request"))
        self.assertEqual(self.cards({"state": "reading", "prefill_tok_s_mean": 820}, self.LAST, self.TOTALS)["prefill"], ("820", "Prefill now"))

    def test_single_token_last_request_is_not_a_decode_sample(self):
        last = {**self.LAST, "output_tokens": 1, "decode_tok_s": 5000}
        self.assertEqual(self.cards({"state": "idle"}, last, None)["speed"], (None, "Decode"))
        self.assertEqual(self.cards({"state": "idle"}, last, self.TOTALS)["speed"], ("40.0", "Decode · run average"))

    def test_a_run_of_one_token_requests_has_no_decode_average(self):
        """#8545, seen live on the Compact engine: one 1-token request gave "Decode avg 6,666.7 t/s" from the run totals (1 token in 0.15 ms of decode time)."""
        one = {"requests": 1, "prompt_tokens": 25, "reused": 0, "output_tokens": 1, "prompt_ms": 120.0, "decode_ms": 0.15}
        last = {"output_tokens": 1, "decode_tok_s": 6666.7, "prompt_ms": 120.0, "prompt_tokens": 25, "reused": 0}
        self.assertEqual(self.cards({"state": "idle"}, last, one)["speed"], (None, "Decode"))
        two = {**one, "requests": 2, "output_tokens": 2, "decode_ms": 0.3}
        self.assertEqual(self.cards({"state": "idle"}, last, two)["speed"], (None, "Decode"))
        real = {**one, "requests": 2, "output_tokens": 202, "decode_ms": 4000.0}
        self.assertEqual(self.cards({"state": "idle"}, last, real)["speed"], ("50.5", "Decode · run average"))

    def test_the_model_header_average_has_the_same_guard(self):
        """The "Decode avg" figure of the model header (renderMonitor) is a second place that divides the totals: it must not read thousands from one-token requests either."""
        line = next(l for l in (WEB / "app.js").read_text(encoding="utf-8").splitlines() if 'avg.push(["Decode avg"' in l)
        self.assertIn("totals.output_tokens > Math.max(1, totals.requests || 0)", line)

    def test_without_totals_it_is_the_last_request_and_never_an_invented_zero(self):
        for totals in (None, {}, {"output_tokens": 0, "decode_ms": 0, "prompt_tokens": 0, "prompt_ms": 0}):
            cards = self.cards({"state": "idle"}, self.LAST, totals)
            self.assertEqual(cards["speed"], ("50.5", "Decode last request"), totals)
            self.assertEqual(cards["prefill"], ("500", "Prefill last request"), totals)
        cards = self.cards({"state": "idle"}, None, None)
        self.assertEqual(cards["speed"], (None, "Decode"))
        self.assertEqual(cards["prefill"], (None, "Prefill"))


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class MonitorPage(unittest.TestCase):
    def average(self, rows):
        source = function_source((WEB / "monitor.js").read_text(encoding="utf-8"), "averageDecodeSpeed")
        return run_node(f"{source}\nconsole.log(JSON.stringify(averageDecodeSpeed({json.dumps(rows)})));")

    def test_it_is_token_weighted_over_the_finished_requests(self):
        long_one = {"timings": {"predicted_n": 19511, "predicted_ms": 386000}}
        short_one = {"timings": {"predicted_n": 11, "predicted_ms": 410}}
        self.assertAlmostEqual(self.average([long_one, short_one]), (19511 + 11) / (386410 / 1000), places=6)
        self.assertGreater(self.average([long_one, short_one]), 50, "a plain mean of the two (about 38) would let the short one count as much as the long one")

    def test_requests_without_timings_or_with_one_token_are_left_out(self):
        self.assertIsNone(self.average([]))
        self.assertIsNone(self.average([{}, {"timings": None}, {"timings": {"predicted_n": 1, "predicted_ms": 10}}, {"timings": {"predicted_n": 5, "predicted_ms": 0}},
                                        {"timings": {"predicted_n": "9", "predicted_ms": 5}}]))
        self.assertEqual(self.average([{"timings": {"predicted_n": 100, "predicted_ms": 2000}}, {}]), 50)

    def test_the_card_says_what_it_shows(self):
        html = (WEB / "monitor.html").read_text(encoding="utf-8")
        self.assertIn("Avg. decode", html)
        self.assertIn("Tokens per second", html)
        self.assertNotIn("Last decode speed", html)
        js = (WEB / "monitor.js").read_text(encoding="utf-8")
        self.assertIn('text("speed",speed(averageDecodeSpeed(finished)))', js)


class AddedCodeIsDisplayOnly(unittest.TestCase):
    """What the patch added reads numbers the page already has and writes text with textContent: no request, no eval, no markup, no address."""

    def test_nothing_but_arithmetic_and_text(self):
        pieces = [cards_block((WEB / "app.js").read_text(encoding="utf-8")), function_source((WEB / "monitor.js").read_text(encoding="utf-8"), "averageDecodeSpeed"),
                  (Path(__file__).resolve().parents[1] / "strata_cli" / "overview.py").read_text(encoding="utf-8")]
        pieces[2] = pieces[2][pieces[2].index("def run_average_speed"):pieces[2].index("def _cards")]
        forbidden = re.compile(r"\b(fetch|XMLHttpRequest|WebSocket|sendBeacon|eval|Function|import|require|innerHTML|insertAdjacentHTML|document\.write|"
                               r"subprocess|socket|urllib|requests|os\.system|open)\s*\(|https?://|\.src\s*=|new Image")
        for piece in pieces:
            self.assertIsNone(forbidden.search(piece), forbidden.search(piece) and forbidden.search(piece).group(0))
        self.assertIn("textContent", (WEB / "monitor.js").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()



@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class EngineTotal(unittest.TestCase):
    """ai-factory patch (owner 2026-11-28): the Decode card shows what the engine writes, not one request's speed."""

    def cards(self, live, last, totals):
        return MonitorTab.cards(self, live, last, totals)

    def test_three_slots_decoding_show_their_sum_and_each(self):
        live = {"state": "idle", "slots": [{"state": "decoding", "tok_s": 29.0}, {"state": "decoding", "tok_s": 30.0},
                                           {"state": "reading", "tok_s": None}, {"state": "decoding", "tok_s": 28.0}]}
        self.assertEqual(self.cards(live, MonitorTab.LAST, MonitorTab.TOTALS)["speed"], ("87.0", "Decode now · 3 requests · 29.0 each"))

    def test_the_run_total_divides_by_the_wall_time_and_keeps_the_per_request_average(self):
        totals = dict(MonitorTab.TOTALS, decode_wall_ms=400000.0)   # 40000 tokens: 100 t/s on the wall, 40 per request
        self.assertEqual(self.cards({"state": "idle"}, MonitorTab.LAST, totals)["speed"], ("100.0", "Decode · run total · 40.0 per request"))

    def test_an_older_server_without_wall_time_keeps_the_run_average(self):
        self.assertEqual(self.cards({"state": "idle"}, MonitorTab.LAST, MonitorTab.TOTALS)["speed"], ("40.0", "Decode · run average"))


class DecodeSpans(unittest.TestCase):
    def test_overlapping_spans_count_once_and_gaps_are_not_counted(self):
        from serve.server import add_span
        spans = []
        self.assertEqual(add_span(spans, 10.0, 10.0), 10.0)    # [0, 10]
        self.assertEqual(add_span(spans, 12.0, 6.0), 12.0)     # [6, 12] overlaps: [0, 12]
        self.assertEqual(add_span(spans, 30.0, 5.0), 17.0)     # [25, 30] after a gap
        self.assertEqual(add_span(spans, 31.0, 0.0), 17.0)     # nothing decoded
        self.assertEqual(spans, [[0.0, 12.0], [25.0, 30.0]])
