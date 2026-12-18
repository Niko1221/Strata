"""Unit tests for Strata's pluggable NPU inference backend (`serve/npu_backend.py`)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Iterator

import pytest

from serve import npu_backend


class _FakeNpuProvider:
    name = "fake_npu"

    def __init__(self) -> None:
        self.loaded_path: str | None = None
        self.loaded_loras: list[dict[str, Any]] = []
        self.unloaded = False

    def is_available(self) -> tuple[bool, str]:
        return True, ""

    def load(self, model_path: str, loras: list[dict[str, Any]], cfg: dict[str, Any]) -> None:
        self.loaded_path = model_path
        self.loaded_loras = list(loras)

    def unload(self) -> None:
        self.unloaded = True

    def generate_stream(self, prompt: str, max_tokens: int, sampling: dict[str, Any],
                        cancel: threading.Event) -> Iterator[str]:
        for word in ["Hello", " from", " NPU", "!"]:
            if cancel.is_set():
                break
            yield word


def test_npu_server_engine_lifecycle_streaming_and_metrics(tmp_path: Path) -> None:
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"fake-onnx")
    fake = _FakeNpuProvider()
    eng = npu_backend.NpuServerEngine(
        {
            "model_path": str(model_file),
            "max_context": 8192,
            "loras": [{"path": "/tmp/lora.gguf", "scale": 0.8}],
        },
        provider=fake,
    )
    assert not eng.is_alive()
    out = "".join(eng.generate_text("Hi", max_tokens=16))
    assert out == "Hello from NPU!"
    assert eng.is_alive()
    assert fake.loaded_path == str(model_file)
    assert len(fake.loaded_loras) == 1
    m = eng.metrics()
    assert m["device"] == "npu"
    assert m["provider"] == "fake_npu"
    assert m["lora_count"] == 1
    assert m["generated_tokens"] == 4
    eng.stop()
    assert not eng.is_alive()
    assert fake.unloaded is True


def test_npu_server_engine_cancellation_and_missing_model(tmp_path: Path) -> None:
    fake = _FakeNpuProvider()
    missing = npu_backend.NpuServerEngine({"model_path": str(tmp_path / "nope.onnx")}, provider=fake)
    with pytest.raises(npu_backend.NpuUnavailable):
        missing.start()

    model_file = tmp_path / "m.onnx"
    model_file.write_bytes(b"x")
    eng = npu_backend.NpuServerEngine({"model_path": str(model_file)}, provider=fake)
    cancel = threading.Event()
    pieces = []
    for piece in eng.generate_text("Hi", cancel=cancel):
        pieces.append(piece)
        cancel.set()
    assert pieces == ["Hello"]


def test_resolve_chat_template_precedence_and_in_memory_render(tmp_path: Path) -> None:
    import json
    from serve.frontend import ChatTemplate

    model_dir = tmp_path / "ov-model"
    model_dir.mkdir()
    tok_dir = tmp_path / "tokenizer"
    tok_dir.mkdir()
    fallback = tmp_path / "global.jinja"
    fallback.write_text("GLOBAL", encoding="utf-8")

    # 5. Global fallback when nothing else exists
    p, src, origin = npu_backend.resolve_chat_template({"model_path": str(model_dir)}, tok_dir, fallback)
    assert p == fallback and src is None and origin == "strata_default"

    # 4. Configured tokenizer_dir/chat_template.jinja
    tok_tpl = tok_dir / "chat_template.jinja"
    tok_tpl.write_text("TOKDIR", encoding="utf-8")
    p, src, origin = npu_backend.resolve_chat_template({"model_path": str(model_dir)}, tok_dir, fallback)
    assert p == tok_tpl and src is None and origin == "tokenizer_dir/chat_template.jinja"

    # 3. model_dir/tokenizer_config.json (string chat_template, read in memory without writing to model_dir)
    qwen25_tpl = (
        "{%- for message in messages -%}"
        "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}"
    )
    (model_dir / "tokenizer_config.json").write_text(json.dumps({"chat_template": qwen25_tpl}), encoding="utf-8")
    p, src, origin = npu_backend.resolve_chat_template({"model_path": str(model_dir)}, tok_dir, fallback)
    assert p is None and src == qwen25_tpl and origin == "model_dir/tokenizer_config.json"
    rendered = ChatTemplate(p, source=src).render([{"role": "user", "content": "7 * 9"}])
    assert "<|im_start|>user\n7 * 9<|im_end|>" in rendered
    assert "<think>" not in rendered

    # 3b. model_dir/tokenizer_config.json with list-of-dicts format
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": [{"name": "tool", "template": "TOOL"}, {"name": "default", "template": qwen25_tpl}]}),
        encoding="utf-8",
    )
    p, src, origin = npu_backend.resolve_chat_template({"model_path": str(model_dir)}, tok_dir, fallback)
    assert p is None and src == qwen25_tpl and origin == "model_dir/tokenizer_config.json"

    # 2. model_dir/chat_template.jinja beats tokenizer_config.json
    model_jinja = model_dir / "chat_template.jinja"
    model_jinja.write_text("MODEL_JINJA", encoding="utf-8")
    p, src, origin = npu_backend.resolve_chat_template({"model_path": str(model_dir)}, tok_dir, fallback)
    assert p == model_jinja and src is None and origin == "model_dir/chat_template.jinja"

    # 1. Explicit chat_template_file (--chat-template) beats everything
    explicit = tmp_path / "override.jinja"
    explicit.write_text("EXPLICIT", encoding="utf-8")
    p, src, origin = npu_backend.resolve_chat_template(
        {"model_path": str(model_dir), "chat_template_file": str(explicit)}, tok_dir, fallback
    )
    assert p == explicit and src is None and origin == "explicit (override.jinja)"
