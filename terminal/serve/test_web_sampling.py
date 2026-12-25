"""serve/test_web_sampling.py - the web page sends no sampling of its own until the user changes it (0.1.45, #2685).

The page used to send temperature 0.6 / top_p 0.95 / top_k 20 with every request, so the server's model-card defaults
(thinking 1.0, not thinking 0.7 + presence penalty) never applied to it.  Pins, with node, the page's own functions:
untouched (the shown defaults, or the old stored 0.6) sends nothing, a changed value is sent whole, 0 is greedy.
Skipped without node.

    python -m unittest serve.test_web_sampling -v
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parent / "web" / "app.js"


def slice_between(src: str, start: str, end: str) -> str:
    a = src.index(start)
    return src[a:src.index(end, a)]


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class WebSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = APP.read_text(encoding="utf-8")
        cls.defaults = slice_between(src, "const DEFAULTS", "let settings")
        cls.thinking = slice_between(src, "function thinkingForFamily", "// the texts that depend")
        cls.shared = slice_between(src, "function sharedDefaults", "async function saveShared")
        cls.body = slice_between(src, "  if (!(settings.temperature > 0)) {", "  if (settings.seed)")
        cls.effort_body = slice_between(src, "  if (!finishing) {", "  if (!(settings.temperature > 0)) {")

    def run_js(self, settings: dict, pieces: str):
        js = (self.defaults + "function projectionLoaded() { return false; }\n" + self.shared +
              f"\nconst settings = {json.dumps(settings)};\nconst body = {{}};\n{pieces}\n"
              "console.log(JSON.stringify({body, shared: sharedDefaults(settings)}));")
        out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def sampling(self, **kw):
        s = {"thinking": "high", "temperature": 1.0, "top_p": 0.95, "top_k": 20, "max": "", "seed": "", "esp": True}
        s.update(kw)
        r = self.run_js(s, self.body)
        return r["body"], r["shared"]

    def test_untouched_sends_nothing(self):
        body, shared = self.sampling(temperature=1.0)
        self.assertEqual(body, {})
        self.assertEqual(shared, {"reasoning_effort": "high"})

    def test_changed_values_are_sent_whole(self):
        body, shared = self.sampling(temperature=0.3)
        self.assertEqual(body, {"temperature": 0.3, "top_p": 0.95, "top_k": 20})
        self.assertEqual(shared["temperature"], 0.3)
        body, _ = self.sampling(top_k=40)
        self.assertEqual(body, {"temperature": 1.0, "top_p": 0.95, "top_k": 40})
        body, _ = self.sampling(temperature=0.6, top_p=0.9)
        self.assertEqual(body["temperature"], 0.6)
        body, _ = self.sampling(temperature=0.6)  # explicit user choice of 0.6 is preserved
        self.assertEqual(body, {"temperature": 0.6, "top_p": 0.95, "top_k": 20})

    def test_zero_is_greedy(self):
        body, shared = self.sampling(temperature=0)
        self.assertEqual(body, {"temperature": 0})
        self.assertEqual(shared["temperature"], 0)

    def test_the_old_default_is_shown_as_the_new_one(self):
        src = APP.read_text(encoding="utf-8")
        self.assertIn("OLD_DEFAULT_TEMPERATURE = 0.6", src)
        self.assertRegex(src, r"if \(!settings\.samplingVersion && \+settings\.temperature === OLD_DEFAULT_TEMPERATURE")
        self.assertIsNone(re.search(r"temperature: 0\.6", src))

    def test_muse_thinking_exposes_max_and_sends_xhigh(self):
        js = (
            "let health = {family: 'muse'};\n"
            "const buttons = ['none', 'low', 'medium', 'high', 'max'].map(v => ({dataset: {v}, hidden: false}));\n"
            "const seg = {children: buttons, classList: {toggle() {}}};\n"
            "const $ = id => id === 's-thinking' ? seg : {hidden: false};\n"
            "function projectionLoaded() { return false; }\n"
            + self.defaults + self.thinking + self.shared +
            "\nsyncThinkingUI();\n"
            "const visible = buttons.filter(b => !b.hidden).map(b => b.dataset.v);\n"
            "const map = {};\n"
            "for (const v of ['none', 'low', 'medium', 'high', 'max', 'xhigh', '']) map[v] = thinkingForFamily(v, 'muse');\n"
            "const finishing = false;\n"
            "const settings = {thinking: 'max', temperature: 1.0, top_p: 0.95, top_k: 20, max: '', seed: '', esp: true};\n"
            "const body = {};\n"
            + self.effort_body +
            "\nconst shared = sharedDefaults(settings);\n"
            "const sharedLow = sharedDefaults({...settings, thinking: 'none'});\n"
            "const qwenMax = thinkingForFamily('max', 'qwen');\n"
            "const hy4Max = thinkingForFamily('max', 'hy4');\n"
            "console.log(JSON.stringify({visible, map, body, shared, sharedLow, qwenMax, hy4Max}));\n"
        )
        out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        res = json.loads(out.stdout)
        self.assertEqual(res["visible"], ["low", "medium", "high", "max"])
        self.assertEqual(res["map"], {
            "none": "low", "low": "low", "medium": "medium",
            "high": "high", "max": "max", "xhigh": "max", "": "max",
        })
        self.assertEqual(res["body"], {"reasoning_effort": "xhigh"})
        self.assertEqual(res["shared"], {"reasoning_effort": "xhigh"})
        self.assertEqual(res["sharedLow"], {"reasoning_effort": "low"})
        self.assertEqual(res["qwenMax"], "high")
        self.assertEqual(res["hy4Max"], "max")


if __name__ == "__main__":
    unittest.main()
