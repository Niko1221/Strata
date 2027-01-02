"""Where a Hy4-Flash GGUF start finds its engine: --engine-path / STRATA_BIN, a source build, or the installed engine component
(Windows strata.exe and Linux strata), and the refusal of an engine that lacks the Hy4 GGUF engine."""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from strata_cli.launch import settings as S
from strata_control import engine_component as ec, hy4_flash

GGUF_MARK = b"HY4_FLASH_EXPERT_HOST mode="
EXE_NAME = "strata.exe" if os.name == "nt" else "strata"


def make_exe(path, gguf: bool) -> object:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * 64 + (GGUF_MARK if gguf else b"plain engine") + b"\0" * 64)
    path.chmod(0o755)
    return path


@pytest.fixture(autouse=True)
def no_ambient_engine(monkeypatch):
    monkeypatch.delenv("STRATA_BIN", raising=False)
    monkeypatch.setattr(hy4_flash, "installed_engine", lambda: None)


def test_a_source_build_is_found_with_the_name_of_this_platform(tmp_path):
    src = tmp_path / "repo" / "terminal"
    exe = make_exe(src / "build" / EXE_NAME, True)
    assert hy4_flash.find_engine(S.LaunchSettings(), src) == exe.resolve()


def test_a_visual_studio_release_folder_is_searched(tmp_path):
    src = tmp_path / "repo" / "terminal"
    exe = make_exe(src / "build" / "Release" / EXE_NAME, True)
    assert hy4_flash.find_engine(S.LaunchSettings(), src) == exe.resolve()


def test_the_installed_engine_is_used_when_there_is_no_source_build(tmp_path, monkeypatch):
    installed = make_exe(tmp_path / "components" / "engine" / "0.1.71-x-cuda" / EXE_NAME, True)
    monkeypatch.setattr(hy4_flash, "installed_engine", lambda: installed)
    s = S.LaunchSettings()
    assert hy4_flash.engine_path(s, tmp_path / "terminal") == installed.resolve()
    assert s.engine_path == str(installed.resolve())


def test_engine_path_and_strata_bin_win_and_nothing_else_is_tried(tmp_path, monkeypatch):
    installed = make_exe(tmp_path / "inst" / EXE_NAME, True)
    monkeypatch.setattr(hy4_flash, "installed_engine", lambda: installed)
    mine = make_exe(tmp_path / "mine" / EXE_NAME, True)
    assert hy4_flash.find_engine(S.LaunchSettings(engine_path=str(mine)), tmp_path) == mine.resolve()
    monkeypatch.setenv("STRATA_BIN", str(mine))
    assert hy4_flash.find_engine(S.LaunchSettings(), tmp_path) == mine.resolve()
    monkeypatch.setenv("STRATA_BIN", str(tmp_path / "missing"))                # a named engine that is not there is not replaced by another
    assert hy4_flash.find_engine(S.LaunchSettings(), tmp_path) is None
    with pytest.raises(ValueError, match="local engine build"):
        hy4_flash.engine_path(S.LaunchSettings(engine_path=str(tmp_path / "missing")), tmp_path)


def test_the_engine_with_the_hy4_gguf_engine_wins_over_one_without(tmp_path, monkeypatch):
    src = tmp_path / "repo" / "terminal"
    make_exe(src / "build" / EXE_NAME, False)                                    # an old source build
    installed = make_exe(tmp_path / "inst" / EXE_NAME, True)
    monkeypatch.setattr(hy4_flash, "installed_engine", lambda: installed)
    assert hy4_flash.find_engine(S.LaunchSettings(), src) == installed.resolve()


def test_an_engine_without_the_hy4_gguf_engine_is_refused_by_name(tmp_path, monkeypatch):
    installed = make_exe(tmp_path / "inst" / EXE_NAME, False)                    # e.g. the HIP, SYCL or Metal engine
    monkeypatch.setattr(hy4_flash, "installed_engine", lambda: installed)
    with pytest.raises(ValueError, match="no Hy4-Flash"):
        hy4_flash.require_gguf_engine(S.LaunchSettings(), tmp_path / "terminal")
    ok = make_exe(tmp_path / "ok" / EXE_NAME, True)
    monkeypatch.setattr(hy4_flash, "installed_engine", lambda: ok)
    hy4_flash.require_gguf_engine(S.LaunchSettings(), tmp_path / "terminal")     # no exception


def test_no_engine_at_all_says_how_to_get_one(tmp_path):
    with pytest.raises(ValueError, match="strata update"):
        hy4_flash.engine_path(S.LaunchSettings(), tmp_path / "terminal")


def test_installed_engine_reads_the_component_resolution(tmp_path, monkeypatch):
    monkeypatch.undo()                                                           # this test needs the real installed_engine
    exe = make_exe(tmp_path / "engine" / "0.1.71-x" / EXE_NAME, True)
    monkeypatch.setattr(ec, "resolve", lambda *a, **k: SimpleNamespace(exe=exe))
    assert hy4_flash.installed_engine() == exe
    monkeypatch.setattr(ec, "resolve", lambda *a, **k: SimpleNamespace(exe=tmp_path / "gone"))
    assert hy4_flash.installed_engine() is None

    def missing(*a, **k):
        raise ec.EngineMissing("nothing matched", tmp_path)
    monkeypatch.setattr(ec, "resolve", missing)
    assert hy4_flash.installed_engine() is None


def test_capabilities_are_remembered_per_file_and_follow_a_changed_file(tmp_path):
    exe = make_exe(tmp_path / EXE_NAME, False)
    assert "gguf" not in hy4_flash.runtime_capabilities(str(exe))
    exe.write_bytes(b"\0" * 200 + GGUF_MARK)                                     # a new size: a new answer
    assert "gguf" in hy4_flash.runtime_capabilities(str(exe))
    assert hy4_flash.runtime_capabilities(str(tmp_path / "nothing")) == set()
