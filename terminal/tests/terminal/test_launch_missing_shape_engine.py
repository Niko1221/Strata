"""A launch plan warns when a verified feed cannot supply the selected HIP build."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from strata_cli.launch.runner import Runner
from strata_cli.launch.settings import LaunchSettings
from strata_control import acquisition, feed, signing, updater


@pytest.fixture
def runner(tmp_path):
    settings = LaunchSettings(
        family="nemochonk", model="Compact", vision="off", context=65536,
        data_dir=str(tmp_path / "data"), gpus=[1],
    )
    return Runner(settings, feed=str(tmp_path / "strata-feed.json"),
                  components_dir=str(tmp_path / "components"))


@pytest.fixture
def signed_feed():
    return SimpleNamespace(shape_engines=[
        feed.EnginePackage(
            version="0.1.85", platform="windows-x86_64", backend="hip",
            variant="", archs=("gfx1100",), min_driver={}, min_runtime=None,
            build_id="test", url="fixture", format="zip", size=1, sha256="",
            manifest_sha256="", installed_bytes=1, shape="nemochonk",
        ),
    ])


@pytest.mark.parametrize("gfx, missing", [("gfx1101", True), ("gfx1100", False)])
def test_plan_reports_package_for_selected_hip_gpu(runner, signed_feed, monkeypatch, gfx, missing):
    runner.look_up_feed = True
    monkeypatch.delenv(acquisition.ENV, raising=False)
    (state_file := updater.State(Path(runner.components_dir)).path).parent.mkdir(parents=True)
    state_file.write_text('{"feed":{"sequence":159}}', encoding="utf-8")
    hardware = {"platform": "windows-x86_64", "backend": "hip", "gfx": [gfx], "gfx_main": gfx}
    with (patch.object(updater, "detect_hardware", return_value=hardware) as detect,
          patch.object(signing, "load_trusted_keys", return_value={}),
          patch.object(feed, "fetch", return_value=signed_feed) as fetch):
        result = runner.download_plan()
    assert result["engine_missing"]
    assert detect.call_args.args[0]["HIP_VISIBLE_DEVICES"] == "1"
    assert fetch.call_args.args[0] == runner.feed
    assert fetch.call_args.kwargs["last_sequence"] == 159
    if missing:
        assert "has no HIP engine" in result["text"]
        assert gfx in result["text"]
        assert "downloaded first" not in result["text"]
    else:
        assert "downloaded first" in result["text"]


def test_a_failed_feed_read_keeps_the_existing_plan(runner, monkeypatch):
    runner.look_up_feed = True
    monkeypatch.delenv(acquisition.ENV, raising=False)
    hardware = {"platform": "windows-x86_64", "backend": "hip", "gfx": ["gfx1101"]}
    with (patch.object(updater, "detect_hardware", return_value=hardware),
          patch.object(feed, "fetch", side_effect=feed.FeedError("unavailable")) as fetch):
        assert "downloaded first" in runner.download_plan()["text"]
    fetch.assert_called_once()


@pytest.mark.parametrize("explicit_plan", [False, True])
def test_interactive_and_offline_plans_do_not_read_the_feed(runner, explicit_plan):
    runner.look_up_feed = explicit_plan
    with patch.object(feed, "fetch") as fetch:
        if explicit_plan:
            with acquisition.forbidden():
                result = runner.download_plan()
        else:
            result = runner.download_plan()
    fetch.assert_not_called()
    assert "downloaded first" in result["text"]
