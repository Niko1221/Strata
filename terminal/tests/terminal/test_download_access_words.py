"""rc0235 QA: a Hugging Face 401 on a download said "check your internet connection", which is misleading when the repository is not public yet.  An HTTP 401 / 403 from a repository now says
that the repository needs access (and that the internet is fine), a 404 that the file is not there; a real network error keeps the internet wording.  setup.download is shared by every family's
pack, tokenizer and picture-reader fetch, so one test of the shared path covers them all."""

from __future__ import annotations

import http.server
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)
import setup  # noqa: E402

HF = "https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Ultra/resolve/main/NemoChonk-Nano-95B-A7B-Ultra.strata"
INTERNET = "check your internet connection"


class Words(unittest.TestCase):
    def test_hugging_face_401_and_403_say_access_not_internet(self):
        for code in (401, 403):
            head, hint = setup.http_words(code, HF)
            self.assertEqual(head, f"Hugging Face says this repository needs access (HTTP {code}): it may not be public yet. Nothing is wrong with your internet connection.")
            self.assertNotIn(INTERNET, head + hint)

    def test_404_says_the_file_is_not_there(self):
        head, hint = setup.http_words(404, HF)
        self.assertIn("Hugging Face does not have this file (HTTP 404)", head)
        self.assertIn("Nothing is wrong with your internet connection", head)
        self.assertNotIn(INTERNET, hint)

    def test_other_answers_are_not_ours(self):
        for code in (200, 400, 429, 500, 503):
            self.assertIsNone(setup.http_words(code, HF))

    def test_another_host_is_named(self):
        head, _ = setup.http_words(401, "https://example.org/a/b.bin")
        self.assertIn("example.org says this address needs access (HTTP 401)", head)


class Handler(http.server.BaseHTTPRequestHandler):
    code = 401

    def _answer(self):
        self.send_response(self.server.code)
        self.send_header("Content-Length", "0")
        self.end_headers()

    do_GET = do_HEAD = _answer

    def log_message(self, *a):
        pass


class Served(unittest.TestCase):
    """The shared download path against a server that answers with one status."""

    def run_download(self, code=None, url=None):
        srv = None
        if code is not None:
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            srv.code = code
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            url = f"http://127.0.0.1:{srv.server_address[1]}/pack.strata"
        lines = []
        try:
            with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "say", side_effect=lambda m="": lines.append(str(m))), \
                    mock.patch.object(setup, "event"), mock.patch.object(setup.time, "sleep"), mock.patch.object(setup, "model_source", return_value="huggingface"):
                with self.assertRaises(SystemExit):
                    setup.download(url, Path(d) / "pack.strata", "the model")
        finally:
            if srv:
                srv.shutdown()
        return "\n".join(lines)

    def test_401_403_404_from_a_server(self):
        for code in (401, 403, 404):
            text = self.run_download(code)
            self.assertIn(f"(HTTP {code})", text, code)
            self.assertIn("Nothing is wrong with your internet connection", text, code)
            self.assertNotIn(INTERNET, text, code)

    def test_a_connection_error_keeps_the_internet_wording(self):
        text = self.run_download(None, "http://127.0.0.1:9/pack.strata")                  # nothing listens on the discard port
        self.assertNotIn("needs access", text)
        self.assertTrue("looks offline" in text or INTERNET in text, text)                  # the network rule's own words (netpolicy), not ours

    def test_a_server_error_keeps_the_internet_wording(self):
        text = self.run_download(500)
        self.assertNotIn("needs access", text)
        self.assertNotIn("Nothing is wrong", text)


if __name__ == "__main__":
    unittest.main()
