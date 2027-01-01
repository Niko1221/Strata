"""Regression tests for strata_control.hy4_flash.gguf_sibling_of (#12611)."""
from __future__ import annotations

import os
from pathlib import Path

from strata_control import hy4_flash


def _make_exe(path: Path, payload: bytes) -> Path:
    path.write_bytes(payload)
    if os.name != "nt":
        path.chmod(0o755)
    return path


def test_gguf_sibling_preferred_even_when_sq_binary_has_gguf_marker(tmp_path: Path) -> None:
    sq_name = "strata-hy4.exe" if os.name == "nt" else "strata-hy4"
    gguf_name = "strata-hy4-gguf.exe" if os.name == "nt" else "strata-hy4-gguf"

    # Legacy SQ binary carries the false-positive marker that previously short-circuited routing.
    sq_exe = _make_exe(tmp_path / sq_name, b"arch=hy4flash format=gguf\n")
    gguf_exe = _make_exe(tmp_path / gguf_name, b"HY4_FLASH_EXPERT_HOST mode=\n")

    assert hy4_flash.gguf_sibling_of(sq_exe) == gguf_exe.resolve()
    assert hy4_flash.gguf_sibling_of(gguf_exe) is None


def test_gguf_sibling_returns_none_without_sibling(tmp_path: Path) -> None:
    sq_name = "strata-hy4.exe" if os.name == "nt" else "strata-hy4"
    single_exe = _make_exe(tmp_path / sq_name, b"arch=hy4flash format=gguf\n")

    assert hy4_flash.gguf_sibling_of(single_exe) is None
