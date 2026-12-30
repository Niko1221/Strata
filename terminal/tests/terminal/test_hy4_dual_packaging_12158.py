"""Regression tests for #12158: dual-target CUDA strata-hy4 (SQ .strata + strata-hy4-gguf)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

from serve.server_parts import http_api
from strata_cli.launch import settings as LS
from strata_control import hy4_flash, shape_engine


def test_shape_engine_registers_hy4_gguf_extra_program():
    assert "strata-hy4-gguf" in shape_engine.extra_programs(shape_engine.HY4_SHAPE)


def test_find_engine_prefers_gguf_sibling_in_dual_build(tmp_path):
    """#12158: When both legacy SQ `strata-hy4` and `strata-hy4-gguf` live in engine/build,
    GGUF launches pick `strata-hy4-gguf` while respecting explicit `--engine-path`."""
    ext = ".exe" if os.name == "nt" else ""
    build = tmp_path / "engine" / "build"
    build.mkdir(parents=True)
    sq = build / f"strata-hy4{ext}"
    gg = build / f"strata-hy4-gguf{ext}"
    sq.write_bytes(b"STRATA\x00\x01 legacy strata reader")
    gg.write_bytes(b"HY4_FLASH_EXPERT_HOST mode= --expert-vram strata-hy4-gguf")
    sq.chmod(0o755)
    gg.chmod(0o755)

    s = LS.LaunchSettings(family="hy4-flash", model="IQ2_CH")
    picked = hy4_flash.find_engine(s, tmp_path / "terminal")
    assert picked == gg.resolve()

    # Explicit --engine-path stays respected verbatim
    s_exp = LS.LaunchSettings(family="hy4-flash", model="IQ2_CH", engine_path=str(sq))
    assert hy4_flash.find_engine(s_exp, tmp_path / "terminal") == sq.resolve()


def test_component_exe_routes_gguf_and_sq_configs_independently(tmp_path):
    """#12158: Existing saved `component:strata-hy4` configs for BOTH SQ `.strata` (`arch=hy4flash`)
    and Hy4.1-Flash GGUF (`arch=hy4-flash`) resolve to their matching binary inside the same package."""
    ext = ".exe" if os.name == "nt" else ""
    sq = tmp_path / f"strata-hy4{ext}"
    gg = tmp_path / f"strata-hy4-gguf{ext}"
    sq.write_bytes(b"STRATA\x00\x01 legacy strata reader")
    gg.write_bytes(b"HY4_FLASH_EXPERT_HOST mode= --expert-vram strata-hy4-gguf")
    sq.chmod(0o755)
    gg.chmod(0o755)

    with mock.patch.object(http_api.engine_component, "expand", return_value=str(sq)):
        # Legacy SQ .strata config stays on strata-hy4
        assert Path(http_api._component_exe("component:strata-hy4", {"arch": "hy4flash"})).resolve() == sq.resolve()
        # Hy4.1-Flash GGUF config routes transparently to strata-hy4-gguf sibling
        assert Path(http_api._component_exe("component:strata-hy4", {"arch": "hy4-flash"})).resolve() == gg.resolve()


def test_dual_cuda_packaging_script_dry_run():
    repo = Path(__file__).resolve().parents[3]
    script = repo / "tools" / "packaging" / "hy4" / "build_cuda.py"
    out = subprocess.check_output([sys.executable, str(script), "--variant", "cuda13", "--dry-run"], text=True)
    plan = json.loads(out)
    assert plan["shape"] == "hy4"
    assert "-DSTRATA_BUILD_HY4=ON" in plan["configure"]
    assert "-DSTRATA_BUILD_HY4_FLASH=ON" in plan["configure"]
    assert any(b.startswith("strata-hy4-gguf") for b in plan["binaries"])
    assert any(b in ("strata-hy4", "strata-hy4.exe") for b in plan["binaries"])
