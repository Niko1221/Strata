"""NemoChonk-Nano-95B-A7B's chat protocol (serve/nemochonk_dialect.py): the model's own template
(tests/data/nemochonk/chat_template.jinja, from the published GGUF repository) rendered by serve's ChatTemplate,
the effort words, and the system / user / assistant turns.  No tokenizer file needed."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import nemochonk_dialect as D  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402

DATA = TERMINAL / "tests" / "data" / "nemochonk"


class Template(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ct = ChatTemplate(DATA / "chat_template.jinja")

    def test_is_the_nemochonk_template(self):
        self.assertTrue(D.is_nemochonk_template(self.ct.source))
        self.assertFalse(D.is_nemochonk_template((TERMINAL / "serve" / "chat_template.jinja").read_text(encoding="utf-8")))

    def test_turns(self):
        u = [{"role": "user", "content": "hi"}]
        self.assertEqual(self.ct.render(u, add_generation_prompt=True),
                         '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]hi[/INST]')
        s = self.ct.render([{"role": "system", "content": "be brief"}] + u, add_generation_prompt=True)
        self.assertTrue(s.startswith("<s>[SYSTEM_PROMPT]be brief[/SYSTEM_PROMPT][MODEL_SETTINGS]"))
        h = self.ct.render(u + [{"role": "assistant", "content": "yo"}], add_generation_prompt=False)
        self.assertTrue(h.endswith("[INST]hi[/INST]yo</s>"))

    def test_effort_words(self):
        u = [{"role": "user", "content": "hi"}]
        for given, want in (("high", "high"), ("max", "max"), ("xhigh", "max"), ("medium", "high"),
                            ("off", "low"), ("bogus", "low")):
            with self.subTest(given):
                self.assertIn(f'"reasoning_effort": "{want}"', self.ct.render(u, reasoning_effort=given))

    def test_effort_kwargs(self):
        self.assertEqual(D.effort_kwargs(None), {})
        self.assertEqual(D.effort_kwargs("high"), {"reasoning_effort": "high"})
        self.assertEqual(D.effort_kwargs(False), {"reasoning_effort": "low"})
        with self.assertRaises(ValueError):
            D.effort_kwargs("bogus")

    def test_template_kwargs_never_raise(self):
        for given in ("low", "medium", "max", "off", "bogus", None):
            D.template_kwargs({"reasoning_effort": given})

    def test_tool_role_raises(self):
        with self.assertRaises(Exception):
            self.ct.render([{"role": "user", "content": "hi"}, {"role": "tool", "content": "x"}])


if __name__ == "__main__":
    unittest.main()
