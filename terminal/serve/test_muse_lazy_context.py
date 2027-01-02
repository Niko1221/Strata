"""Regression tests for #13170: lazy Muse-Glimmer engine advertises configured --ctx / --capacity before load."""

from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path

SERVE_DIR = Path(__file__).resolve().parent
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

from server import ByteTokenizer, ChatTemplate, Service, StrataEngine, serve


class MuseLazyContextTests(unittest.TestCase):
    def test_lazy_muse_parses_all_glimmer_context_spellings_in_order(self):
        cases = [
            (["--ctx", "131072"], 131072),
            (["--capacity", "65536"], 65536),
            (["--max-context", "32768"], 32768),
            (["--max-context", "32768", "--ctx", "65536"], 65536),
            (["--ctx", "131072", "--capacity", "65536"], 65536),
            (["--capacity", "65536", "--max-context", "131072"], 131072),
            ([], 4096),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                eng = StrataEngine("strata-glimmer", args, lazy=True)
                self.assertFalse(eng.alive())
                self.assertEqual(eng.max_context, expected)
                eng.close()

        eng_flag = StrataEngine("custom-engine-bin", ["--ctx", "131072"], lazy=True, muse=True)
        self.assertEqual(eng_flag.max_context, 131072)
        eng_flag.close()

    def test_http_v1_models_advertises_configured_context_before_first_request(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate(SERVE_DIR / "chat_template.jinja")
        for args, expected in [
            (["--ctx", "131072"], 131072),
            (["--capacity", "65536"], 65536),
            (["--max-context", "32768", "--ctx", "65536"], 65536),
        ]:
            with self.subTest(args=args):
                engine = StrataEngine("strata-glimmer", args, lazy=True)
                svc = Service(engine, tok, tpl)
                httpd = serve(svc, port=0)
                try:
                    url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/models"
                    with urllib.request.urlopen(url, timeout=10) as resp:
                        payload = json.loads(resp.read().decode())
                    entry = payload["data"][0]
                    self.assertFalse(engine.alive())
                    self.assertEqual(entry["max_model_len"], expected)
                    self.assertEqual(entry["limit"]["context"], expected)
                    self.assertEqual(entry["meta"]["n_ctx"], expected)
                finally:
                    httpd.shutdown()
                    httpd.server_close()
                    engine.close()


if __name__ == "__main__":
    unittest.main()
