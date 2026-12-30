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


def test_hy4_gguf_version_banner_matches_target_and_check_program(tmp_path):
    """#12608 / #12599: dual-target `strata-hy4-gguf` must announce `strata-hy4-gguf <ver>`
    so Control's shape_engine.check_program() accepts it and still rejects mismatched banners."""
    repo = Path(__file__).resolve().parents[3]
    cmake_text = (repo / "engine" / "cmake" / "hy4_flash_gguf.cmake").read_text(encoding="utf-8")
    main_text = (repo / "engine" / "src" / "hy4flash_gguf" / "main.cpp").read_text(encoding="utf-8")
    assert 'STRATA_HY4_PROGRAM_NAME="${_strata_hy4_standalone_target}"' in cmake_text
    assert 'std::printf("%s %s\\n", STRATA_HY4_PROGRAM_NAME, STRATA_ENGINE_VERSION);' in main_text

    def _run_stub(banner: str):
        stub = tmp_path / "stub.py"
        stub.write_text(f'print("{banner}")\n', encoding="utf-8")
        real_run = subprocess.run

        def _fake_run(cmd, **kwargs):
            return real_run([sys.executable, str(stub)], **kwargs)

        prog = tmp_path / ("strata-hy4-gguf.exe" if os.name == "nt" else "strata-hy4-gguf")
        prog.write_bytes(b"stub")
        with mock.patch("subprocess.run", side_effect=_fake_run):
            return shape_engine.check_program(prog, "strata-hy4-gguf")

    assert _run_stub("strata-hy4-gguf 0.1.99") == (True, "")
    assert _run_stub("strata-hy4 0.1.99") == (False, shape_engine.NO_SHAPE_ANSWER)


def test_hy4_cli_compat_kv_aliases_and_peer_device_flags():
    """#12599 / #12583: strata-hy4-gguf accepts legacy `--kv int8/i8/q8/fp16` aliases and
    strata-hy4 accepts `--hy4-peer-device` / `--hy4-device` / `--no-resident-experts`."""
    repo = Path(__file__).resolve().parents[3]
    kv_src = (repo / "engine" / "src" / "hy4flash_gguf" / "kv_cache.cu").read_text(encoding="utf-8")
    for alias in ('"int8"', '"INT8"', '"i8"', '"I8"', '"q8"', '"q8_0"', '"fp16"', '"FP16"', '"f16"'):
        assert alias in kv_src, f"missing KV alias {alias} in kv_cache.cu"
    sq_src = (repo / "engine" / "src" / "hy4flash" / "run" / "hy4_main.hip.cpp").read_text(encoding="utf-8")
    assert '"--hy4-peer-device"' in sq_src
    assert '"--hy4-device"' in sq_src
    assert '"--no-resident-experts"' in sq_src
