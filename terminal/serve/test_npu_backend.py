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
