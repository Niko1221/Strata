"""Unit tests for Strata's managed `llama-server` fallback backend (`serve/llama_backend.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from serve import llama_backend


def test_build_llama_args_includes_loras_template_mmproj_and_sampling() -> None:
    cfg = {
        "model_path": "/models/llama-3.2-8b-Q4_K_M.gguf",
        "max_context": 16384,
        "gpu_layers": 99,
        "parallel": 2,
        "kv_quant": "int8",
        "mmproj_path": "/models/mmproj-f16.gguf",
        "chat_template_file": "/models/custom.jinja",
        "loras": [
            {"path": "/loras/style.gguf", "scale": 1.0},
            {"path": "/loras/domain.gguf", "scale": 0.65},
        ],
        "sampling": {"temperature": 0.4, "top_p": 0.9, "top_k": 32},
    }
    args = llama_backend.build_llama_args(cfg, 18080)
    assert "-m" in args and "/models/llama-3.2-8b-Q4_K_M.gguf" in args
    assert "--port" in args and "18080" in args
    assert "-c" in args and "16384" in args
    assert "-ctk" in args and "q8_0" in args
    assert "--mmproj" in args and "/models/mmproj-f16.gguf" in args
    assert "--chat-template-file" in args and "/models/custom.jinja" in args
    assert "--lora" in args and "/loras/style.gguf" in args
    assert "--lora-scaled" in args and "/loras/domain.gguf" in args and "0.65" in args
    assert "--temp" in args and "0.4" in args


def test_parse_prometheus_metrics() -> None:
    sample = """
    # HELP llamacpp:prompt_tokens_seconds Prompt speed
    llamacpp:prompt_tokens_seconds 1420.5
    llamacpp:predicted_tokens_seconds 86.25
    llamacpp:kv_cache_usage_ratio 0.37
    llamacpp:requests_processing 1
    """
    m = llama_backend.parse_prometheus_metrics(sample)
    assert m["prompt_tps"] == pytest.approx(1420.5)
    assert m["decode_tps"] == pytest.approx(86.25)
    assert m["kv_usage"] == pytest.approx(0.37)
    assert m["requests_processing"] == pytest.approx(1.0)


def test_find_llama_server_respects_explicit_cfg_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = tmp_path / "llama-server.exe"
    fake.write_bytes(b"MZ")
    assert llama_backend.find_llama_server({"llama_server_exe": str(fake)}) == fake
    monkeypatch.setenv("STRATA_LLAMA_SERVER", str(fake))
    assert llama_backend.find_llama_server({}) == fake
