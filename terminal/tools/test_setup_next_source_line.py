"""0.2.32 QA: a download whose first source fails (ModelScope: SSL EOF) and whose next source works printed "Setup stopped. Fix the item above and run it
again" before it went on and finished (exit 0).  Inside a source loop with another source to come (setup.next_source_follows), fail() ends only that
source: its [X] line is said, the event is a warning, and the loop's own "trying the next one" line follows.  The last source's failure (and every other
fail()) still stops setup as before."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402

STOP = "Setup stopped. Fix the item above"


class FailInsideASourceLoop(unittest.TestCase):
    def said(self, fn):
        lines, events = [], []
        with mock.patch.object(setup, "say", side_effect=lambda m="": lines.append(str(m))), \
                mock.patch.object(setup, "event", side_effect=lambda name, **f: events.append(name)):
            with self.assertRaises(SystemExit) as cm:
                fn()
        return "\n".join(lines), events, cm.exception.code

    def test_a_next_source_means_no_stop_line_and_a_warning_event(self):
        def go():
            with setup.next_source_follows(True):
                setup.fail("cannot reach www.modelscope.cn (EOF occurred in violation of protocol)", "check your internet connection")
        text, events, code = self.said(go)
        self.assertIn("[X]  cannot reach www.modelscope.cn", text)
        self.assertNotIn(STOP, text)
        self.assertEqual((events, code), (["warning"], 1))

    def test_the_last_source_and_a_plain_fail_still_stop(self):
        for follows in (False, None):
            def go(follows=follows):
                if follows is None:
                    setup.fail("the disk is full")
                else:
                    with setup.next_source_follows(follows):
                        setup.fail("cannot reach huggingface.co")
            text, events, code = self.said(go)
            self.assertIn(STOP, text, follows)
            self.assertEqual((events, code), (["error"], 1), follows)

    def test_the_flag_is_restored_after_the_attempt(self):
        with setup.next_source_follows(False):
            self.assertFalse(setup._NEXT_SOURCE[0])
            with setup.next_source_follows(True):
                self.assertTrue(setup._NEXT_SOURCE[0])
            self.assertFalse(setup._NEXT_SOURCE[0])
        with setup.fail_carries_on():
            with setup.next_source_follows(False):          # the last host inside a step setup goes on without: still no stop
                self.assertTrue(setup._NEXT_SOURCE[0])
        self.assertFalse(setup._NEXT_SOURCE[0])


class TheFallbackPath(unittest.TestCase):
    def test_modelscope_fails_hugging_face_works_and_no_stop_line_is_said(self):
        """ling32_fetch with two sources: the first download fails as setup.download fails on an SSL EOF, the second writes the file."""
        lines = []
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)

            def download(url, dst, what, **kw):
                if "modelscope" in url:
                    setup.fail(f"cannot reach {url.split('/')[2]} (EOF occurred in violation of protocol)", "check your internet connection and run it again")
                Path(dst).write_bytes(b"x")

            with mock.patch.object(setup, "say", side_effect=lambda m="": lines.append(str(m))), \
                    mock.patch.object(setup.ling32_family, "sources", return_value=["ms", "hf"]), \
                    mock.patch.object(setup.ling32_family, "urls_for", side_effect=lambda name, src: [f"https://{'www.modelscope.cn' if src == 'ms' else 'huggingface.co'}/x/{name}"]), \
                    mock.patch.object(setup, "download", side_effect=download), \
                    mock.patch.object(setup, "ling32_have", return_value=False), \
                    mock.patch.object(setup, "ling32_verify", return_value=None):
                got = setup.ling32_fetch(None, "model.gguf", folder, False)
            self.assertTrue(got.is_file())
        text = "\n".join(lines)
        self.assertIn("cannot reach www.modelscope.cn", text)
        self.assertIn("trying the next one", text)
        self.assertNotIn(STOP, text)

    def test_qa_s_case_the_mtp_strata_through_qwen4_fetch(self):
        """QA, Linux 0.2.32, the Load repair of the main route: Qwen4-35B-A3B-MTP.strata, ModelScope ended with an SSL EOF, Hugging Face worked
        (phaseA-tests/rel0232/evidence-mtp/linux-vast-lin5-setup-log-load1.txt).  qwen4_fetch -> qwen4_download over the two hosts."""
        name = setup.qwen4_family.MTP_FILE
        lines, events = [], []
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)

            def download(url, dst, what, **kw):
                if "modelscope" in url:
                    setup.fail("cannot reach www.modelscope.cn (<urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol (_ssl.c:1010)>)",
                               "check your internet connection and run it again")
                Path(dst).write_bytes(b"x")

            urls = [f"https://www.modelscope.cn/models/x/resolve/master/{name}", f"https://huggingface.co/x/resolve/abc/{name}"]
            with mock.patch.object(setup, "say", side_effect=lambda m="": lines.append(str(m))), \
                    mock.patch.object(setup, "event", side_effect=lambda n, **f: events.append(n)), \
                    mock.patch.object(setup, "qwen4_have", return_value=False), \
                    mock.patch.object(setup.qwen4_family, "sources", return_value=["auto"]), \
                    mock.patch.object(setup, "qwen4_repo_plan", return_value=(urls, (), None)), \
                    mock.patch.object(setup, "download", side_effect=download), \
                    mock.patch.object(setup, "qwen4_verify", return_value=None):
                got = setup.qwen4_fetch(None, name, folder, False)
            self.assertTrue(got.is_file())
        text = "\n".join(lines)
        self.assertIn("[X]  cannot reach www.modelscope.cn", text)
        self.assertIn("did not work; trying the next host (huggingface.co)", text)
        self.assertNotIn(STOP, text)
        self.assertNotIn("error", events)

    def test_an_optional_file_that_no_host_has_goes_on_without_it(self):
        """qwen4_optional (the Vision file / the draft layer): every host fails, setup goes on without the file: the [X] lines, the plain
        "could not be fetched: <what> is off" line, no "Setup stopped", no error event, and None returned."""
        name = setup.qwen4_family.VISION_FILE
        lines, events = [], []
        with tempfile.TemporaryDirectory() as d:
            def download(url, dst, what, **kw):
                setup.fail(f"cannot reach {url.split('/')[2]}", "check your internet connection and run it again")

            urls = [f"https://www.modelscope.cn/m/{name}", f"https://huggingface.co/m/{name}"]
            with mock.patch.object(setup, "say", side_effect=lambda m="": lines.append(str(m))), \
                    mock.patch.object(setup, "event", side_effect=lambda n, **f: events.append(n)), \
                    mock.patch.object(setup, "qwen4_have", return_value=False), \
                    mock.patch.object(setup.qwen4_family, "find_file", return_value=None), \
                    mock.patch.object(setup.qwen4_family, "sources", return_value=["auto"]), \
                    mock.patch.object(setup, "qwen4_repo_plan", return_value=(urls, (), None)), \
                    mock.patch.object(setup, "download", side_effect=download):
                got = setup.qwen4_optional(None, name, Path(d), False, None, what="pictures")
        self.assertIsNone(got)
        text = "\n".join(lines)
        self.assertEqual(text.count("[X]  cannot reach"), 2)
        self.assertIn("could not be fetched: going on without pictures", text)
        self.assertNotIn(STOP, text)
        self.assertNotIn("error", events)

    def test_every_source_failing_still_stops_with_the_line(self):
        lines = []
        with tempfile.TemporaryDirectory() as d:
            def download(url, dst, what, **kw):
                setup.fail(f"cannot reach {url.split('/')[2]}", "check your internet connection and run it again")

            with mock.patch.object(setup, "say", side_effect=lambda m="": lines.append(str(m))), \
                    mock.patch.object(setup.ling32_family, "sources", return_value=["ms", "hf"]), \
                    mock.patch.object(setup.ling32_family, "urls_for", side_effect=lambda name, src: [f"https://{src}.example/{name}"]), \
                    mock.patch.object(setup, "download", side_effect=download), \
                    mock.patch.object(setup, "ling32_have", return_value=False):
                with self.assertRaises(SystemExit):
                    setup.ling32_fetch(None, "model.gguf", Path(d), False)
        self.assertEqual("\n".join(lines).count(STOP), 1)


if __name__ == "__main__":
    unittest.main()
