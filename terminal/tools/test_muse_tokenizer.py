"""The Muse-Glimmer Q8 tokenizer annotation is specific to this model."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gguf_reader
from strata_tokenizer import Tokenizer, UnknownPreTokenizer


class MuseVocabularyTests(unittest.TestCase):
    def test_only_recognized_muse_llama4_uses_inkling_rules(self):
        tokens = [""] * 202048
        for i, token in ((200000, "<|begin_of_text|>"), (200001, "<|end_of_text|>"),
                         (200008, "<|eot|>"), (200018, "<|finetune_right_pad|>")):
            tokens[i] = token
        md = {"general.architecture": "muse-glimmer", "tokenizer.ggml.pre": "llama4",
              "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": tokens,
              "tokenizer.ggml.merges": ["a b"] * 439802, "tokenizer.ggml.bos_token_id": 200000,
              "tokenizer.ggml.eos_token_id": 200001, "tokenizer.ggml.eot_token_id": 200008,
              "tokenizer.ggml.padding_token_id": 200018}
        with patch.object(gguf_reader, "GGUFFile", return_value=SimpleNamespace(metadata=md)), \
                patch.object(Tokenizer, "__init__", return_value=None) as build:
            Tokenizer.from_gguf("unused")
            self.assertEqual(build.call_args.args[3], "inkling2")
            with patch.dict(md, {"general.architecture": "llama"}):
                Tokenizer.from_gguf("unused")
                self.assertEqual(build.call_args.args[3], "llama4")
            with patch.dict(md, {"tokenizer.ggml.eot_token_id": 0}):
                with self.assertRaises(UnknownPreTokenizer):
                    Tokenizer.from_gguf("unused")
            tokens[200000] = "<bad>"
            with self.assertRaises(UnknownPreTokenizer):
                Tokenizer.from_gguf("unused")

    def test_whole_piece_and_explicit_control_boundaries(self):
        tk = Tokenizer(["a", "b", "ab", "<|eot|>"], [], [1, 1, 1, 3], "inkling2")
        self.assertEqual(tk.encode("ab<|eot|>", parse_special=True), [2, 3])
        tk.ignore_merges = False
        tk.clear_caches()
        self.assertEqual(tk.encode("ab<|eot|>", parse_special=True), [0, 1, 3])
