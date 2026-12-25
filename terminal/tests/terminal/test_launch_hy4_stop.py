"""`strata launch --stop --preset hy4-flash` (the stop line of Tencent's README) finds a Hy4-Flash GGUF launch however it was started:
a launch with no name of its own is named "hy4-flash", so its profile is launch-hy4-flash. `--stop` without a preset still stops every launch."""
from __future__ import annotations

import contextlib
import io
from unittest import mock

import pytest

from strata_cli.cli import main
from strata_cli.launch import cmd as C, settings as S
from strata_cli.launch.runner import Runner, launch_name_of
from strata_control import engine_component as ec, models
from tests.terminal.launch_support import HW_12, Home, catalog
from tests.terminal.test_models import gguf_fixture


@pytest.fixture
def gguf(tmp_path):
    path = tmp_path / "Hy4-flash-Q4_K_M-00001-of-00001.gguf"
    path.write_bytes(gguf_fixture(architecture="hy_v4_flash", expert_type=12))
    return path


def test_an_unnamed_hy4_gguf_launch_is_named_hy4_flash(gguf, tmp_path, monkeypatch):
    monkeypatch.setattr("strata_cli.launch.runner.launch_dir", lambda create=True: tmp_path)
    s = S.LaunchSettings(family="hy4-flash", model_path=str(gguf), context=131072)
    assert S.unnamed_hy4_gguf_name(s) == "hy4-flash"
    assert launch_name_of(s) == "hy4-flash"
    with Home():
        assert Runner(s, catalog=catalog()).profile == "launch-hy4-flash"
    # a name the person gave is theirs; another model, a custom build and the .strata family keep their old names
    assert launch_name_of(S.LaunchSettings(family="hy4-flash", model_path=str(gguf), name="Office")) == "office"
    assert S.unnamed_hy4_gguf_name(S.LaunchSettings(family="qwen", model="IQ3_S")) is None
    assert launch_name_of(S.LaunchSettings(family="qwen", model="IQ3_S", context=131072)).startswith("iq3_s-128k-")
    strata = S.LaunchSettings(family="hy4-flash", model="SQ-64")
    assert S.unnamed_hy4_gguf_name(strata) is None
    assert launch_name_of(strata).startswith("sq-64-default-")
    assert S.unnamed_hy4_gguf_name(S.LaunchSettings(family="hy4-flash", model_path=str(gguf), custom_id="my-tune")) is None


def test_a_flag_launch_of_a_hy4_gguf_without_a_name_plans_as_hy4_flash(gguf, tmp_path):
    """The command the release check ran: strata launch --family hy4-flash --model-path <file> (no --save-preset)."""
    exe = tmp_path / "strata"
    exe.write_bytes(b"\0" * 32 + b"HY4_FLASH_EXPERT_HOST mode=" + b"\0" * 32)
    exe.chmod(0o755)
    pack = tmp_path / "pack"
    from strata_control import hy4_flash
    for name in hy4_flash.PACK_FILES:
        p = pack / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("fixture")
    out = io.StringIO()
    from strata_cli.launch import catalog as catalog_module
    real_catalog = catalog_module.Catalog                          # a fixed NVIDIA computer, whatever this machine has
    with Home(), contextlib.redirect_stdout(out), \
            mock.patch.object(ec, "detect_backend", return_value=("cuda", "fixed for the test")), \
            mock.patch.object(models, "hy4_gguf_runs_here", return_value=True), \
            mock.patch.object(catalog_module, "Catalog", lambda *a, **k: real_catalog(*a, **{**k, "hardware": HW_12})):
        main(["launch", "--family", "hy4-flash", "--model-path", str(gguf), "--engine-path", str(exe), "--pack-path", str(pack),
              "--plan", "--no-tui"])
    assert "Plan for 'hy4-flash':" in out.getvalue(), out.getvalue()[:400]


def test_stop_with_the_preset_finds_the_launch_and_stop_alone_still_stops_all():
    from strata_control import profiles, runtime
    from strata_cli.launch import access
    running = {"launch-hy4-flash": {"state": "ready"}, "launch-other": {"state": "ready"}}
    stopped = []

    def stop(prof, timeout=180):
        stopped.append(prof)
        return {"ok": True}

    with mock.patch.object(runtime, "status", side_effect=lambda p: running.get(p, {"state": "stopped"})), \
            mock.patch.object(runtime, "stop", side_effect=stop), \
            mock.patch.object(access, "stop_tunnel"), \
            mock.patch.object(profiles, "list_profiles", return_value=[{"id": "launch-hy4-flash"}, {"id": "launch-other"}, {"id": "app-x"}]):
        assert C._stop_all("launch-" + S.slug("hy4-flash")) == 0          # what `--stop --preset hy4-flash` calls
        assert stopped == ["launch-hy4-flash"]
        stopped.clear()
        assert C._stop_all(None) == 0                                     # `--stop` with no preset
        assert sorted(stopped) == ["launch-hy4-flash", "launch-other"]
