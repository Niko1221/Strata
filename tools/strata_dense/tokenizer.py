"""Qwen3 text support using Strata's byte BPE and the Qwen2 splitting rule."""
from __future__ import annotations

import unicodedata

import regex

from tools.strata_tokenizer import Tokenizer

from .model import Model


# Qwen/Qwen3-0.6B tokenizer.json declares NFC, this split and byte-level BPE.
# The qwen35 splitter additionally groups Unicode combining marks.
_SPLIT = regex.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


class Qwen3Text:
    def __init__(self, model: Model):
        m = model.metadata
        if m.get("tokenizer.ggml.model") != "gpt2" or m.get("tokenizer.ggml.pre") != "qwen2":
            raise ValueError("Text input requires embedded Qwen2 byte BPE")
        words = m.get("tokenizer.ggml.tokens")
        types = m.get("tokenizer.ggml.token_type")
        merges = m.get("tokenizer.ggml.merges")
        if not (isinstance(words, list) and isinstance(types, list) and isinstance(merges, list)
                and len(words) == len(types) == model.vocab and all(type(t) is int for t in types)
                and all(isinstance(w, str) and w for w in words)
                and all(isinstance(rule, str) for rule in merges)
                and len(merges) == len(set(merges))):
            raise ValueError("Invalid Qwen3 vocabulary or merges")
        if sum(len(w) for w, t in zip(words, types) if t in (3, 4)) > 65536:
            raise ValueError("Oversized special-token set")
        self.bpe = Tokenizer(words, merges, types)
        # Keep the new split local to this handle. Never change a process-wide rule.
        self.bpe.pre = "qwen2"
        self.bpe._split = _SPLIT.findall
        self.stop = {self._id(model, "eos")}
        self.bos = [self._id(model, "bos")] if m.get("tokenizer.ggml.add_bos_token") else []
        for marker in ("<|im_end|>", "<|endoftext|>"):
            if marker in self.bpe.special_tokens:
                self.stop.add(self.bpe.special_tokens[marker])

    @staticmethod
    def _id(model, kind):
        token = model.metadata.get(f"tokenizer.ggml.{kind}_token_id")
        if type(token) is not int or not 0 <= token < model.vocab:
            raise ValueError(f"Invalid {kind} token ID")
        return token

    def encode(self, prompt: str, *, chat=False) -> list[int]:
        if not prompt:
            raise ValueError("The prompt is empty")
        plain = self.bpe.encode(unicodedata.normalize("NFC", prompt), parse_special=False)
        if not chat:
            return self.bos + plain
        # Single user turn, thinking disabled. Never evaluate a GGUF template.
        for marker in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
            if marker not in self.bpe.special_tokens:
                raise ValueError("The Qwen3 single-turn chat markers are missing")
        prefix = self.bpe.encode("<|im_start|>user\n", parse_special=True)
        suffix = self.bpe.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", parse_special=True)
        return self.bos + prefix + plain + suffix

    def decode(self, tokens: list[int]) -> str:
        return self.bpe.decode(tokens)
