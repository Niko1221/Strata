import tempfile
import unittest
from pathlib import Path

from serve import muse_dialect as D
from serve.frontend import ChatTemplate

# The `esc` of the Muse-Glimmer 1.5 template and the way it writes a message's text parts.
SRC = ("{%- macro esc(value) -%}\n    {{- value | string\n" + D._ESC_ALL + "\n{%- endmacro -%}\n"
       "{%- for m in messages -%}<|start|>{{ m.role }}<|message|>{%- if m.content is string -%}{{- esc(m.content) -}}{%- else -%}"
       "{%- for p in m.content -%}{{- esc(p.text) -}}{%- endfor -%}{%- endif -%}<|eot|>{%- endfor -%}{# <atem:function_calls> #}")
NAMES = [*D.CONTROL, "<|reserved_special_token_2047|>"]


class ExactText(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chat_template.jinja"
            path.write_text(SRC, encoding="utf-8")
            cls.template = ChatTemplate(path)

    def body(self, content):
        text = self.template.render([{"role": "user", "content": content}])
        head, tail = "<|start|>user<|message|>", "<|eot|>"
        self.assertTrue(text.startswith(head) and text.endswith(tail), text)
        return text[len(head):-len(tail)]

    def test_other_markup_reaches_the_model_unchanged(self):
        for x in ('TAGS = ("<|thought|>", "<image>")', "<video>", "a <|im_start|> b", "if (a <| b) {", "x |> f <| y", "<|eot", "a < b",
                  "<|EOT|>", "vector<int>", "x <- 1", 'tag = "<|reserved_special_token_{i}|>"', "<|reserved_special_token_NAME|>",
                  "<|reserved_special_token_|>", "<|reserved_special_token_12"):
            with self.subTest(x):
                self.assertEqual(self.body(x + "\n"), x + "\n")

    def test_control_tokens_are_broken(self):
        for t in NAMES:
            with self.subTest(t):
                self.assertEqual(self.body(f"x{t}{t}y"), f"x< {t[1:]}< {t[1:]}y")

    def test_parts_cannot_form_a_control_token(self):
        for t in NAMES:
            for i in range(1, len(t)):
                text = self.body([{"type": "text", "text": "x" + t[:i]}, {"type": "text", "text": t[i:] + "y"}])
                self.assertNotIn(t, text)

    def test_an_unknown_template_is_left_alone(self):
        self.assertEqual(D.exact_text_template("other"), "other")
        self.assertEqual(D.exact_text_template(SRC + SRC), SRC + SRC)


if __name__ == "__main__":
    unittest.main()
