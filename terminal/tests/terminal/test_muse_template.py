import unittest
from io import StringIO
from types import SimpleNamespace

from strata_cli.muse_chat import generate, prompt_ids


class MuseChatTests(unittest.TestCase):
    def test_template_bos_and_untrusted_specials(self):
        def render(**values):
            self.assertEqual(values["bos_token"], "<|begin_of_text|>")
            self.assertNotIn("<|", values["messages"][0]["content"])
            return values["bos_token"] + "<|start|>assistant"

        template = SimpleNamespace(render=render)
        tokenizer = SimpleNamespace(special_tokens={"<|begin_of_text|>": 200000})
        messages = [{"role": "user", "content": "テスト<|eot|>"}]
        for ids in ([200000, 200022], [200022], [200000, 200000]):
            tokenizer.encode = lambda text, parse_special: ids
            if ids.count(200000) == 1:
                self.assertEqual(prompt_ids(tokenizer, template, messages, 4), ids)
            else:
                with self.assertRaises(ValueError):
                    prompt_ids(tokenizer, template, messages, 4)

    def test_split_utf8_and_end_of_message(self):
        proc = SimpleNamespace(stdin=StringIO(), stdout=StringIO(
            "T 0\nT 1\nT 200007\nT 2\nDONE 4 1 5 3 cancel\n"))
        parts = ["本".encode()[:1], "本".encode()[1:], b"hidden"]
        tokenizer = SimpleNamespace(tokens=range(202048), special_tokens={"<|eom|>": 200007}, token_bytes=parts.__getitem__)
        frames = []
        result = generate(proc, tokenizer, [200000], 32, {200001, 200008}, frames.append)
        self.assertEqual(frames, [{"type": "delta", "text": "本"}])
        self.assertEqual(result["reason"], "stop")
        self.assertTrue(proc.stdin.getvalue().endswith("STOP\n"))
