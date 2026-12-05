"""The web Monitor's RAM card: this PC's memory in its own card, with what is left over beside it, and a sparkline of
the server's own ram_used history - the figures the System RAM bar under the context gauge already draws, now where the
other system cards are. The card sits between CPU and Disk read, and the Monitor stays English-only with plain title=
text, like the rest of the tab.

The value formatting runs serve/web/app.js in node with stand-ins for the page's helpers (no browser), as
serve/test_web_monitor_notes.py does; the markup pins next to it need no node.

    python -m pytest serve/test_web_monitor_ram.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"
NODE = shutil.which("node")
GIB = 1024 ** 3
HINT = ("What this PC has in use, Strata and every other program together, and what is left over for new work. "
        "The bar under the Context fill gauge shows the same figure.")


def run_node(source: str) -> object:
    done = subprocess.run([NODE, "-e", source], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
    return json.loads(done.stdout)


def function_source(text: str, name: str) -> str:
    start = text.index(f"function {name}(")
    return text[start:text.index("\n}\n", start) + 3]


def metrics_block(text: str) -> str:
    a = text.index("const METRICS = [")
    return text[a:text.index("];", a)]


def cpu_ram_block(text: str) -> str:
    """renderMonitor's lines for the CPU and RAM cards, ending with the RAM card's sparkline."""
    start = text.index('  setMetric("cpu",')
    end = text.index('  spark("sp-ram"', start)
    return text[start:text.index("\n", end) + 1]


class RamCardMarkup(unittest.TestCase):
    """What is on the page, read as text: the card is in the row, it names itself, and it reads the server's own keys."""

    def test_the_card_sits_between_the_cpu_and_the_disk_card(self):
        metrics = metrics_block((WEB / "app.js").read_text(encoding="utf-8"))
        for key in ('key: "cpu"', 'key: "ram"', 'key: "disk"'):
            self.assertIn(key, metrics)
        self.assertLess(metrics.index('key: "cpu"'), metrics.index('key: "ram"'))
        self.assertLess(metrics.index('key: "ram"'), metrics.index('key: "disk"'))
        self.assertIn('icon: "memory"', metrics)
        self.assertIn('series: "ram_used"', metrics)

    def test_the_card_names_itself_and_says_what_it_counts(self):
        app = (WEB / "app.js").read_text(encoding="utf-8")
        metrics = metrics_block(app)
        self.assertIn('label: "RAM"', metrics)
        self.assertIn(HINT, metrics, "a card that reads like the other memory cards still says it is the whole PC")
        self.assertIn('<symbol id="i-memory"', (WEB / "sprite.svg").read_text(encoding="utf-8"), "the icon exists")
        self.assertNotIn('tr("monitor.', app, "the Monitor stays English-only, with no catalog keys")

    def test_the_server_still_samples_the_series_the_card_draws(self):
        """hardware.ram_used and its history are what the card reads: pinned so the two cannot drift apart."""
        telemetry = (WEB.parent / "telemetry.py").read_text(encoding="utf-8")
        self.assertRegex(telemetry, r'for k in \([^)]*"ram_used"')
        self.assertIn('s["ram_used"], s["ram_total"]', telemetry)

    def test_the_card_and_the_bar_under_the_gauge_read_the_same_figures(self):
        app = (WEB / "app.js").read_text(encoding="utf-8")
        card = cpu_ram_block(app)
        for read in ("hw.ram_used", "hw.ram_total"):
            self.assertIn(read, card, "the card reads the server's hardware block")
            self.assertIn(read, app[app.index('$("ram-text")'):app.index('$("temp-text")')],
                          "and so does the bar under the context gauge: one figure, shown twice")


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class RamCardValues(unittest.TestCase):
    def cards(self, hw, st=None, h=None):
        app = (WEB / "app.js").read_text(encoding="utf-8")
        stubs = ("const els = {}; const $ = (id) => (els[id] ||= {id, textContent: '', innerHTML: '', title: ''});\n"
                 "const esc = (s) => String(s);\n"
                 "const fmt = (n, d = 0) => (n == null ? '–' : Number(n).toFixed(d));\n"
                 "const gb = (b, d = 1) => (b == null ? '–' : fmt(b / 1073741824, d));\n"
                 "const sparks = []; const spark = (...a) => sparks.push(a);\n")
        script = (stubs + function_source(app, "setMetric") +
                  f"function run(hw, st, h) {{\n{cpu_ram_block(app)}\n}}\n"
                  f"run({json.dumps(hw)}, {json.dumps(st or {})}, {json.dumps(h or {})});\n"
                  "console.log(JSON.stringify([[$('mv-ram').innerHTML, $('ms-ram').textContent], sparks]));")
        return run_node(script)

    def test_it_shows_used_memory_and_the_room_left_over(self):
        card, sparks = self.cards({"cpu": 30, "ram_used": 24 * GIB, "ram_total": 64 * GIB},
                                  {"cores": 16, "threads": 24}, {"ram_used": [20 * GIB, 24 * GIB]})[0]
        self.assertEqual(card, ["24.0<small>/ 64 GB</small>", "38% in use · 40.0 GB free"],
                         "used big, total small, and what is left over where a model would have to fit")
        self.assertEqual(sparks, [["sp-cpu", None, 100], ["sp-ram", [20 * GIB, 24 * GIB], 64 * GIB]],
                         "the sparkline follows the server's own ram_used history, scaled to this machine")

    def test_no_reading_is_a_dash_and_no_invented_reason(self):
        self.assertEqual(self.cards({})[0][0], ["–", ""], "a machine that reports no memory says nothing more")

    def test_used_without_a_total_still_shows_the_used_figure(self):
        self.assertEqual(self.cards({"ram_used": 24 * GIB})[0][0], ["24.0<small>GB</small>", ""],
                         "no percentage and no room invented")


if __name__ == "__main__":
    unittest.main()
