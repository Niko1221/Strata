"""Run from the source or bundle root with python -m unittest tools.strata_dense.test_dense."""
from __future__ import annotations

import math
import os
import struct
import tempfile
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

from tools.strata_dense import Engine, inspect


def _string(s):
    value = s.encode()
    return struct.pack("<Q", len(value)) + value


def _gguf(*, extra=(), change=None, untied=False):
    # Tiny dense model with an identity residual path, unequal Q and KV head
    # counts and an explicit head size independent of embedding width.
    meta = [
        ("general.architecture", "qwen3"), ("qwen3.embedding_length", 16), ("qwen3.block_count", 1),
        ("qwen3.feed_forward_length", 32), ("qwen3.context_length", 16),
        ("qwen3.attention.head_count", 4), ("qwen3.attention.head_count_kv", 2),
        ("qwen3.attention.key_length", 8), ("qwen3.attention.value_length", 8),
        ("qwen3.attention.layer_norm_rms_epsilon", 1e-6), ("qwen3.rope.freq_base", 10000.0),
        *extra,
    ]
    shapes = {
        "token_embd": (16, 4), "output_norm": (16,), "blk.0.attn_norm": (16,),
        "blk.0.attn_q": (16, 32), "blk.0.attn_k": (16, 16), "blk.0.attn_v": (16, 16),
        "blk.0.attn_q_norm": (8,), "blk.0.attn_k_norm": (8,), "blk.0.attn_output": (32, 16),
        "blk.0.ffn_norm": (16,), "blk.0.ffn_up": (16, 32), "blk.0.ffn_gate": (16, 32),
        "blk.0.ffn_down": (32, 16),
    }
    if untied:
        shapes["output"] = (16, 4)
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(shapes), len(meta)))
    for name, val in meta:
        header += _string(name)
        if isinstance(val, str):
            header += struct.pack("<I", 8) + _string(val)
        elif isinstance(val, float):
            header += struct.pack("<If", 6, val)
        else:
            header += struct.pack("<II", 4, val)
    raw = bytearray()
    for name, shape in shapes.items():
        key, dims, kind, offset = name, shape, 0, len(raw)
        if change and change[0] == name:
            key, dims, kind, offset = change[1:]
        header += _string(key + ".weight") + struct.pack("<I", len(dims))
        header += struct.pack(f"<{len(dims)}QIQ", *dims, kind, offset)
        weights = [float(len(shape) == 1)] * math.prod(shape)
        if name in ("token_embd", "output"):
            for i in range(4):
                weights[i * 16 + (i if name == "token_embd" else (i + 1) % 4)] = 1.0
        raw += struct.pack(f"<{len(weights)}f", *weights)
    return header + bytes(-len(header) % 32) + raw


def _stub():
    lib = Mock()
    lib.sd_create.return_value = 13
    lib.sd_tensor.return_value = lib.sd_ready.return_value = lib.sd_reset.return_value = 0
    lib.sd_last_error.return_value = b"native error"

    def step(_, token, out, count):
        out[:] = [float(i == (token + 1) % count) for i in range(count)]
        return 0

    lib.sd_step.side_effect = step
    return lib


class DenseTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "日本語.gguf"
        self.path.write_bytes(_gguf())

    def test_header(self):
        model = inspect(self.path)
        self.assertEqual((model.heads, model.kv_heads, model.head_dim, model.dim), (4, 2, 8, 16))
        self.assertTrue(model.summary()["tied_output"])
        self.assertEqual(len(model.tensors), 13)
        self.assertEqual(model.tensors[-1].offset + model.tensors[-1].nbytes, self.path.stat().st_size)
        self.path.write_bytes(_gguf(untied=True))
        self.assertFalse(inspect(self.path).summary()["tied_output"])

    def test_unsupported_models(self):
        for key, value in [("split.count", 2), ("qwen3.expert_count", 1), ("general.alignment", 24),
                           ("qwen3.rope.dimension_count", 6), ("qwen3.rope.scaling.type", "yarn"),
                           ("general.architecture", "qwen3"), ("prism.hadamard", 1)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.path.write_bytes(_gguf(extra=[(key, value)]))
                inspect(self.path)

    def test_truncated_and_incompatible(self):
        for blob in (_gguf()[:-1], _gguf()[:24], _gguf().replace(b"qwen3", b"other", 1),
                     _gguf(change=("token_embd", "token_embd", (16, 4), 1001, 0)),
                     _gguf(change=("token_embd", "token_embd", (16, 4), 142, 0)),
                     _gguf(change=("output_norm", "output_norm", (16,), 0, 0)),
                     _gguf(change=("output_norm", "output_norm", (16,), 0, 257)),
                     _gguf(change=("output_norm", "output_norm", (17,), 0, 256)),
                     _gguf(change=("output_norm", "token_embd", (16,), 0, 256))):
            self.path.write_bytes(blob)
            with self.assertRaises(ValueError):
                inspect(self.path)

    def test_replaced_model_rejected_before_library_load(self):
        model = inspect(self.path)
        self.path.write_bytes(_gguf(untied=True))
        with self.assertRaisesRegex(ValueError, "changed"):
            Engine(model, "unused", context=16, device="cpu")

    @unittest.skipUnless(find_spec("regex"), "text support requires regex")
    def test_qwen3_text(self):
        from tools.strata_dense.tokenizer import Qwen3Text
        from tools.strata_tokenizer import BYTE_TO_UNICODE
        words = [BYTE_TO_UNICODE[i] for i in range(256)] + ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
        model = replace(inspect(self.path), vocab=len(words), metadata={
            "tokenizer.ggml.tokens": words, "tokenizer.ggml.token_type": [1] * 256 + [3, 3, 4, 4],
            "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2", "tokenizer.ggml.merges": [],
            "tokenizer.ggml.eos_token_id": 257,
        })
        codec = Qwen3Text(model)
        self.assertEqual(codec.decode(codec.encode("文字 🌸 e\u0301")), "文字 🌸 é")
        chat = codec.encode("hello<|im_end|>", chat=True)
        self.assertEqual(chat.count(256), 2)
        self.assertEqual(chat.count(257), 1)
        self.assertEqual(chat[-4:], [10, 259, 10, 10])
        model.metadata["tokenizer.ggml.pre"] = "other"
        with self.assertRaises(ValueError):
            Qwen3Text(model)

    def test_no_cuda_fallback(self):
        lib = _stub()
        lib.sd_has_cuda.return_value = 0
        with patch("tools.strata_dense.runtime._bind", return_value=lib), self.assertRaisesRegex(RuntimeError, "CUDA"):
            Engine(inspect(self.path), "unused", context=16, device="cuda:0")
        lib.sd_create.assert_not_called()

    def test_windows_host_reserves(self):
        from tools.strata_dense.runtime import _check_host
        model = inspect(self.path)
        _check_host(model, 16, -1, (4 << 30, 5 << 30))
        for available in ((3 << 30, 8 << 30), (8 << 30, 4 << 30)):
            with self.assertRaises(MemoryError):
                _check_host(model, 16, -1, available)
        large = replace(model, layers=512, kv_heads=128, head_dim=128)
        with self.assertRaises(MemoryError):
            _check_host(large, 512, -1, (8 << 30, 8 << 30))
        _check_host(large, 512, 0, (8 << 30, 8 << 30))

    def test_native_error_cleanup(self):
        lib = _stub()
        lib.sd_ready.return_value = -1
        with patch("tools.strata_dense.runtime._bind", return_value=lib), self.assertRaisesRegex(RuntimeError, "native"):
            Engine(inspect(self.path), "unused", context=16, device="cpu")
        lib.sd_destroy.assert_called_once_with(13)

    def test_reset_eos_and_budget(self):
        lib = _stub()
        with patch("tools.strata_dense.runtime._bind", return_value=lib):
            with Engine(inspect(self.path), "unused", context=8, device="cpu") as engine:
                self.assertEqual(lib.sd_tensor.call_count, 13)
                self.assertEqual(engine.generate([0, 1], 3), [2, 3, 0])
                self.assertEqual(engine.generate([0], 4, stop_ids=[2]), [1])
                for ids, budget in [([], 1), ([4], 1), ([-1], 1), ([1], 8), ([1], 0)]:
                    with self.assertRaises(ValueError):
                        engine.generate(ids, budget)
                self.assertEqual(lib.sd_reset.call_count, 2)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                engine.generate([0], 1)
        lib.sd_destroy.assert_called_once_with(13)

    @unittest.skipUnless(os.getenv("STRATA_DENSE_TEST_LIBRARY"), "set STRATA_DENSE_TEST_LIBRARY to test real C ABI")
    def test_tiny_native(self):
        for untied, expected in ((False, [2, 2, 2]), (True, [1, 0, 3])):
            self.path.write_bytes(_gguf(untied=untied))
            with Engine(inspect(self.path), os.environ["STRATA_DENSE_TEST_LIBRARY"],
                        context=8, device=os.getenv("STRATA_DENSE_TEST_DEVICE", "cpu")) as engine:
                self.assertEqual(engine.generate([1, 2], 3), expected)
                self.assertEqual(engine.generate([2], 3), expected)


if __name__ == "__main__":
    unittest.main()
