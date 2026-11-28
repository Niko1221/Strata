"""Save buttons on the served page: an answer as .md, a code block with its own suffix.

The buttons sit beside the existing copy buttons - one in the answer's footer, one in each code
block's header - and they save on the machine showing the page: the browser's own save dialog
(`showSaveFilePicker`, where it exists) or its download flow, never a request to the server.  The
name carries the right suffix so the file opens in the right program.

    python -m unittest serve.test_web_save_buttons
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

WEB = Path(__file__).with_name("web")
APP = WEB / "app.js"


def source() -> str:
    return APP.read_text(encoding="utf-8")


def block(start: str, end: str = "\n}\n") -> str:
    """The text of one declaration in app.js, from `start` to the next `end`."""
    js = source()
    i = js.index(start)
    j = js.index(end, i) + len(end)
    return js[i:j]


class Buttons(unittest.TestCase):
    def test_a_code_block_saves_beside_copy(self):
        head = block("function codeBlock(lang, code, complete)", "\n}")
        self.assertIn("data-code-copy", head)
        self.assertIn('data-code-save data-lang="${esc(lang || "")}"', head)
        self.assertIn('icon("download")', head)
        self.assertRegex(head, r'data-code-save.{0,200}aria-label="\$\{esc\(tr\("code\.save"',
                         "the button needs a label for screen readers and a tooltip")

    def test_the_answer_saves_beside_copy(self):
        el = block("function msgEl(", "\n}")
        self.assertIn("data-msg-copy", el)
        self.assertIn("data-msg-save", el)
        self.assertRegex(el, r'data-msg-save.{0,220}tr\("chat\.saveAnswer"')

    def test_both_are_hidden_while_the_answer_streams(self):
        js = source()
        self.assertIn('el.querySelector("[data-msg-copy]").hidden = streaming || !m.text;', js)
        self.assertIn('if (sv) sv.hidden = streaming || !m.text;', js)


class Dispatch(unittest.TestCase):
    def test_the_click_delegate_routes_both(self):
        js = source()
        self.assertRegex(js, r'(?s)closest\("\[data-code-save\]"\).{0,400}?saveFile\(codeFileName\(cs\.dataset\.lang\)')
        self.assertRegex(js, r'(?s)closest\("\[data-msg-save\]"\).{0,300}?saveFile\(answerFileName\(\), messages\[i\]\.text')


class Naming(unittest.TestCase):
    """The suffix rule, run in node exactly as the page runs it."""

    def names(self, langs):
        pieces = [block("const SAVE_EXT = {", "};"), block("const stamp = () => {", "\n};"),
                  block("function codeFileName(lang)", "\n}")]
        script = "\n".join(pieces) + "\nconst langs = %s;\n" % json.dumps(langs)
        script += "console.log(JSON.stringify(langs.map(codeFileName)));\n"
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "names.js"
            f.write_text(script, encoding="utf-8")
            r = subprocess.run([node, str(f)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return json.loads(r.stdout)

    def test_a_block_gets_the_suffix_of_its_language(self):
        got = self.names(["python", "javascript", "typescript", "bash", "json", "rust", "cpp"])
        want = [".py", ".js", ".ts", ".sh", ".json", ".rs", ".cpp"]
        for name, ext in zip(got, want):
            self.assertTrue(name.endswith(ext), (name, ext))
            self.assertRegex(name, r"^code-\d{8}-\d{4}\.", name)

    def test_a_language_without_an_extension_keeps_its_name(self):
        self.assertEqual(self.names(["dockerfile", "makefile"]), ["Dockerfile", "Makefile"])

    def test_an_unknown_language_falls_back_to_txt(self):
        self.assertTrue(self.names([""])[0].endswith(".txt"))
        self.assertTrue(self.names(["not-a-language"])[0].endswith(".txt"))

    def test_the_answer_is_markdown(self):
        js = block("const answerFileName = () =>", "\n")
        self.assertIn("answer-${stamp()}.md", js)


class ClientSideOnly(unittest.TestCase):
    """The file goes to the machine showing the page: no request to the server, ever."""

    def test_the_save_path_never_calls_the_network(self):
        body = block("async function saveFile(name, text, btn)", "\n}\n\n")
        self.assertNotIn("fetch(", body)
        self.assertNotIn("XMLHttpRequest", body)
        self.assertNotIn("http://", body)
        self.assertIn("showSaveFilePicker", body, "the browser's dialog when it exists")
        self.assertIn("a.download = name", body, "and its download flow when it does not")

    def test_no_server_side_dialog_endpoint_is_referenced(self):
        js = source()
        self.assertNotRegex(js, r"fetch\(`http")          # no call to a dialog service
        self.assertNotIn(":8098", js)

    def test_the_hint_about_the_browser_setting_is_shown_once(self):
        js = source()
        self.assertIn("let saveHinted = false;", js)
        self.assertRegex(js, r"function hintSaveOnce\(\) {\s*if \(saveHinted\) return;\s*saveHinted = true;")


class Translated(unittest.TestCase):
    KEYS = ("chat.save", "chat.saveAnswer", "code.save", "toast.saved", "toast.downloaded",
            "save.hintTitle", "save.hintBody")

    def test_every_catalog_carries_the_new_keys(self):
        files = sorted((WEB / "locales").glob("*.json"))
        self.assertGreaterEqual(len(files), 10)
        for f in files:
            d = json.loads(f.read_text(encoding="utf-8"))
            for key in self.KEYS:
                self.assertIn(key, d, f.name)
                self.assertNotEqual(str(d[key]).strip(), "", f"{f.name}: {key} is empty")

    def test_the_english_text_lives_in_the_code(self):
        js = source()
        for key in self.KEYS:
            self.assertRegex(js, r'tr\("%s", "([^"]|\\")+"' % re.escape(key), key)


if __name__ == "__main__":
    unittest.main()
