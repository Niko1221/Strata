"""Replica settings flow from launch and source setup into the server run config."""

from __future__ import annotations

import json
from unittest import mock

import pytest

import setup
from serve import replicas
from strata_cli.launch import settings
from strata_cli.launch.runner import LaunchError, Runner
from tests.terminal.launch_support import Home, catalog, run_cli


def test_launch_plan_keeps_explicit_groups_in_a_copyable_flag():
    with Home():
        code, stdout, _ = run_cli(["launch", "--family", "qwen", "--model", "q2_0",
                                    "--replicas", "cuda:0|hip:0", "--plan", "--output", "json"])
    assert code == 0
    plan = json.loads(stdout)["plan"]
    assert plan["settings"]["replicas"] == "cuda:0|hip:0"
    assert '--replicas "cuda:0|hip:0"' in plan["flags"]


def test_launch_aligns_the_primary_before_validating_inherited_groups():
    with Home():
        runner = Runner(settings.LaunchSettings(replicas="hip:0|0"), catalog=catalog())
        cfg = {"backend": "cuda", "gpu": 1}
        with pytest.raises(LaunchError, match="a card is in two replicas"):
            runner.apply_replicas(cfg)
        runner.s.replicas = "hip:0|cuda:0"
        runner.apply_replicas(cfg)
        assert cfg["backend"] == "hip"
        assert replicas.gpu_groups(cfg) == [[0], [0]]
        runner.s.replicas = "off"
        runner.apply_replicas(cfg)
        assert "replicas" not in cfg
        assert cfg["replica_profile"] is False


def test_source_start_saves_groups_and_leaves_placement_to_the_server(tmp_path, monkeypatch):
    path = tmp_path / "strata-test.json"
    config = {"exe": "component:strata-engine", "gpu": 3, "args": [], "open_browser": False}
    path.write_text(json.dumps(config), encoding="utf-8")
    spec = replicas.parse_replicas_spec("cuda:0|hip:0")
    monkeypatch.setattr(setup, "_SETUP_REPLICAS", spec)
    monkeypatch.setattr(setup, "upgrade_config", lambda path, cfg: cfg)
    with mock.patch.object(replicas, "check_backends") as check, mock.patch.object(
            setup.subprocess, "call", return_value=0) as serve, mock.patch.object(setup, "gpus") as picker:
        assert setup.start(path, 18138, gpu=0) == 0
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["replicas"] == spec
    assert saved["gpu"] == 3
    check.assert_called_once_with(["cuda", "hip"])
    picker.assert_not_called()
    assert "--gpu" not in serve.call_args.args[0]
    assert serve.call_args.kwargs["env"][setup.acquisition.ENV] == "1"


def test_numeric_source_start_keeps_the_requested_cards(monkeypatch):
    monkeypatch.setattr(setup, "_SETUP_REPLICAS", 2)
    config = {"gpu": 0}
    with mock.patch.object(replicas, "check_backends"):
        assert setup.source_replica_groups(config, [2, 1]) == [[2], [1]]
    assert config["gpu"] == [2, 1]


def test_unnamed_first_replica_uses_the_detected_backend_for_duplicate_checks():
    config = {"exe": "component:strata-engine", "replicas": replicas.parse_replicas_spec("0|cuda:0")}
    with mock.patch("strata_control.engine_component.detect_backend", return_value=("cuda", "test")):
        replicas.first_replica_engine(config)
    with pytest.raises(replicas.ReplicaConfigError, match="a card is in two replicas"):
        replicas.gpu_groups(config)
