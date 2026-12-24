"""Hy4.1-Flash GGUF engine gating: cuda12 NVIDIA engines without Hy4 GGUF tell the user to upgrade to CUDA 13;
HIP (AMD), SYCL (Intel Arc), and Metal (Apple Silicon) are now first-class supported backends alongside CUDA."""
from __future__ import annotations

import hashlib
import json
import os

import pytest

from strata_cli.launch import settings as S
from strata_control import engine_component as ec, hy4_flash, models
from tests.terminal.test_models import gguf_fixture

EXE = "strata.exe" if os.name == "nt" else "strata"
MARK = b"HY4_FLASH_EXPERT_HOST mode="
WORDS = "Hy4-Flash GGUF is in the CUDA 13 engine: update the NVIDIA driver to 580 or newer, then run the update"


def engine(folder, variant: str, gguf: bool, backend: str = "cuda"):
    """An installed engine package (folder with its manifest) and its program."""
    folder.mkdir(parents=True)
    data = b"\0" * 64 + (MARK if gguf else b"plain engine") + b"\0" * 64
    (folder / EXE).write_bytes(data)
    (folder / EXE).chmod(0o755)
    (folder / ec.MANIFEST).write_text(json.dumps({
        "schema_version": 2, "id": ec.COMPONENT_ID, "version": "0.1.71", "variant": variant,
        "build_id": f"abcdef123456+{variant}.0", "platform": "windows-x86_64" if os.name == "nt" else "linux-x86_64", "backend": backend,
        "archs": ["sm_86"], "entrypoint": EXE,
        "files": [{"path": EXE, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}],
    }), encoding="utf-8")
    return folder / EXE


def test_the_variant_comes_from_the_manifest(tmp_path):
    assert hy4_flash.engine_variant(engine(tmp_path / "a", "cuda12", False)) == "cuda12"
    assert hy4_flash.engine_variant(engine(tmp_path / "b", "cuda13", False)) == "cuda13"
    lone = tmp_path / "src" / EXE
    lone.parent.mkdir()
    lone.write_bytes(b"x")
    assert hy4_flash.engine_variant(lone) == ""


def test_the_refusal_is_specific_for_cuda12_and_all_four_vendors_for_the_rest(tmp_path):
    assert hy4_flash.gguf_refusal(engine(tmp_path / "c12", "cuda12", False)) == WORDS
    msg = hy4_flash.gguf_refusal(engine(tmp_path / "c13", "cuda13", False))
    assert "NVIDIA (CUDA)" in msg and "AMD (HIP)" in msg and "Apple Silicon (Metal)" in msg and "Intel Arc (SYCL)" in msg
    assert hy4_flash.gguf_refusal(engine(tmp_path / "c12g", "cuda12", True)) is None
    assert hy4_flash.gguf_refusal(engine(tmp_path / "c13g", "cuda13", True)) is None
    lone = tmp_path / "src" / EXE
    lone.parent.mkdir()
    lone.write_bytes(b"x")
    assert "no Hy4-Flash (GGUF) support" in hy4_flash.gguf_refusal(lone)


def test_the_launcher_refuses_an_installed_cuda12_engine_with_the_cuda13_words(tmp_path, monkeypatch):
    monkeypatch.delenv("STRATA_BIN", raising=False)
    exe = engine(tmp_path / "inst", "cuda12", False)
    monkeypatch.setattr(hy4_flash, "installed_engine", lambda: exe)
    with pytest.raises(ValueError) as caught:
        hy4_flash.require_gguf_engine(S.LaunchSettings(), tmp_path / "terminal")
    assert str(caught.value) == WORDS
    with pytest.raises(ValueError, match="no Hy4-Flash \\(GGUF\\) support"):
        hy4_flash.require_gguf_engine(S.LaunchSettings(engine_path=str(engine(tmp_path / "c13", "cuda13", False))), tmp_path / "terminal")


@pytest.fixture
def hy4_file(tmp_path):
    path = tmp_path / "hy4.gguf"
    path.write_bytes(gguf_fixture(architecture="hy_v4_flash", expert_type=12))
    return path


def test_plan_import_says_cuda13_when_the_installed_nvidia_engine_is_cuda12(tmp_path, monkeypatch, hy4_file):
    monkeypatch.setenv("STRATA_ENGINE_BACKEND", "cuda")
    exe = engine(tmp_path / "inst", "cuda12", False)
    monkeypatch.setattr(hy4_flash, "installed_engine", lambda: exe)
    plan = models.plan_import(str(hy4_file))
    assert plan["candidate_selection"] is None
    assert plan["issues"] == ["hy4_flash_gguf_needs_cuda13"]
    assert plan["plain_issues"] == [WORDS]
    assert WORDS + "." in plan["messages"]
    assert plan["file_set_status"] == "invalid_or_incomplete"


def test_plan_import_keeps_the_candidate_for_a_cuda_engine_that_has_it_or_is_not_cuda12(tmp_path, monkeypatch, hy4_file):
    monkeypatch.setenv("STRATA_ENGINE_BACKEND", "cuda")
    for variant, gguf in (("cuda12", True), ("cuda13", True), ("cuda13", False)):
        exe = engine(tmp_path / f"{variant}-{gguf}", variant, gguf)
        monkeypatch.setattr(hy4_flash, "installed_engine", lambda exe=exe: exe)
        plan = models.plan_import(str(hy4_file))
        assert plan["candidate_selection"]["family"] == "hy4-flash", (variant, gguf)
    monkeypatch.setattr(hy4_flash, "installed_engine", lambda: None)
    assert models.plan_import(str(hy4_file))["candidate_selection"] is not None


@pytest.mark.parametrize("backend", ["cuda", "hip", "sycl", "metal"])
def test_all_four_gpu_backends_accept_hy41_gguf_import(tmp_path, monkeypatch, hy4_file, backend):
    monkeypatch.setenv("STRATA_ENGINE_BACKEND", backend)
    monkeypatch.setattr(hy4_flash, "installed_engine", lambda: engine(tmp_path / backend, backend, True, backend=backend))
    plan = models.plan_import(str(hy4_file))
    assert not plan["issues"], (backend, plan["issues"])
    assert plan["candidate_selection"]["family"] == "hy4-flash"
    assert plan["candidate_selection"]["model"] == "Q4_K_M"
