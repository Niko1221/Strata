"""Replica settings flow from launch and source setup into the server run config."""

from __future__ import annotations

import json
from unittest import mock

import pytest

import setup
from serve import replicas
from strata_cli.launch import settings
from strata_cli.launch.runner import LaunchError, Runner
from strata_control import engine_component, hy4_gguf, inkling_family, ling32_family, qwen4_family, shape_engine, targets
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
    monkeypatch.setattr(setup, "SHAPE_ENGINE", {})
    monkeypatch.setattr(setup, "upgrade_config", lambda path, cfg: cfg)
    with mock.patch.object(replicas, "check_backends") as check, mock.patch.object(
            setup, "replica_engine_packages") as packages, mock.patch.object(
            setup.subprocess, "call", return_value=0) as serve, mock.patch.object(setup, "gpus") as picker:
        assert setup.start(path, 18138, gpu=0) == 0
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["replicas"] == spec
    assert saved["gpu"] == 3
    check.assert_called_once_with(["cuda", "hip"])
    # every named family's engine package is checked before the start (the base engine here: the config names component:strata-engine)
    packages.assert_called_once_with(["cuda", "hip"], shape=None, title=None)
    picker.assert_not_called()
    assert "--gpu" not in serve.call_args.args[0]
    assert serve.call_args.kwargs["env"][setup.acquisition.ENV] == "1"


def test_setup_precheck_refuses_a_replica_family_without_its_engine(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("STRATA_ALLOW_NO_ENGINE", raising=False)
    monkeypatch.setattr(engine_component, "components_dir", lambda: tmp_path)
    asked = []

    def fake_status(root=None, *, backend=None, **kw):
        asked.append(backend)
        return {"usable": backend == "cuda"}

    monkeypatch.setattr(engine_component, "status", fake_status)
    with pytest.raises(SystemExit) as stopped:
        setup.replica_engine_packages([None, "cuda", "hip"])       # a family-less replica runs the config's engine: nothing to check for it
    assert stopped.value.code == 1
    assert asked == ["cuda", "hip"]
    text = capsys.readouterr().out
    assert "replica 2 (the hip engine)" in text and "strata update --backend" in text


def test_setup_precheck_checks_the_model_shape_engine_per_family(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("STRATA_ALLOW_NO_ENGINE", raising=False)
    monkeypatch.setattr(engine_component, "components_dir", lambda: tmp_path)
    looked = []

    def fake_find(shape, root, *, backend=None, **kw):
        looked.append((shape, backend))
        if backend != "hip":
            return object()
        raise shape_engine.ShapeEngineMissing(shape, "no engine for that card", root)

    monkeypatch.setattr(shape_engine, "find", fake_find)
    with pytest.raises(SystemExit):
        setup.replica_engine_packages(["cuda", "hip"], shape="q4_lite")
    assert looked == [("q4_lite", "cuda"), ("q4_lite", "hip")]
    assert "replica 1 (the hip engine)" in capsys.readouterr().out


def test_setup_precheck_skips_when_the_person_said_yes_or_the_run_builds_it(monkeypatch, tmp_path):
    monkeypatch.setattr(engine_component, "components_dir", lambda: tmp_path)
    monkeypatch.setattr(engine_component, "status", mock.Mock(side_effect=AssertionError("not asked")))
    monkeypatch.setenv("STRATA_ALLOW_NO_ENGINE", "1")
    setup.replica_engine_packages(["cuda", "hip"])                  # the opt-out skips the check, as the fetches do
    monkeypatch.delenv("STRATA_ALLOW_NO_ENGINE")
    asked = []
    monkeypatch.setattr(engine_component, "status", lambda root=None, *, backend=None, **kw: asked.append(backend) or {"usable": True})
    setup.replica_engine_packages(["cuda", "hip"], building="hip")
    assert asked == ["cuda"]                                        # the family this run compiles itself needs no package here


def test_family_shape_names_the_engine_each_family_runs():
    assert setup.family_shape(qwen4_family.FAMILY)[0] == qwen4_family.SHAPE
    assert setup.family_shape(ling32_family.FAMILY)[0] == ling32_family.SHAPE
    assert setup.family_shape(inkling_family.FAMILY)[0] == inkling_family.SHAPE
    assert setup.family_shape("hy4-flash", hy4_gguf.ORDER[0]) == (None, None)     # a GGUF build runs the Strata engine's Hy4 path
    assert setup.family_shape("hy4-flash", "Q4_K_M") == (None, None)
    native = next(m for m, d in setup.HY4_FAMILIES["hy4-flash"]["models"].items() if d.get("format") != "gguf")
    assert setup.family_shape("hy4-flash", native)[0] == "hy4"
    assert setup.family_shape("qwen") == (None, None)                # the plain family: the Strata engine


def test_plan_staleness_is_weighed_for_every_replica_family():
    with Home():
        runner = Runner(settings.LaunchSettings(replicas="cuda:0|hip:0", family="qwen", model="q2_0"), catalog=catalog())
        asked = []

        def fake_status(root=None, *, backend=None, **kw):
            asked.append(backend)
            if backend == "hip":
                return {"usable": True, "engine": {"version": "0.0.1"}}
            return {"usable": False}

        with mock.patch.object(engine_component, "status", fake_status), \
                mock.patch.object(engine_component, "gpu_makes_present", return_value={"cuda", "hip"}), \
                mock.patch.object(targets, "backend_supported", return_value=(True, "")), \
                mock.patch.object(Runner, "needed_engine", return_value=(0, 2, 0)):
            words = runner.preflight_words()
        assert "cuda" in asked and "hip" in asked                    # the plan weighs each family's engine, not the first one only
        assert any("0.0.1" in w and "older than this model needs" in w for w in words)


def test_the_plan_fits_the_first_replicass_family_not_the_pcs_first_make():
    with Home():
        cat = catalog()
        cards = [{"vendor": "nvidia", "name": "RTX 4070 Ti", "vram_gb": 12, "usable": True},
                 {"vendor": "amd", "name": "RX 7900 XTX", "vram_gb": 24, "usable": True}]
        cat.replica_family = "hip"
        assert cat.engine_vendor({"gpus": cards}) == "amd"
        cat.replica_family = "cuda"
        assert cat.engine_vendor({"gpus": cards}) == "nvidia"
        cat.replica_family = None
        with mock.patch.object(engine_component, "detect_backend", return_value=(None, "test")), \
                mock.patch.object(cat, "installed_backend", return_value=None):
            assert cat.engine_vendor({"gpus": cards}) == "nvidia"    # no replica names a family: the PC's own rule answers


def test_settings_from_args_seeds_the_first_replica_family():
    from strata_cli.launch import catalog as catalog_mod
    with Home():
        seen = []
        real = catalog_mod.Catalog

        class Recording(real):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                seen.append(self)

        with mock.patch.object(catalog_mod, "Catalog", Recording):
            code, _, err = run_cli(["launch", "--family", "qwen", "--model", "q2_0",
                                    "--replicas", "cuda:0|hip:0", "--plan", "--output", "json"])
        assert code == 0, err
        assert seen and seen[0].replica_family == "cuda"
        with mock.patch.object(catalog_mod, "Catalog", Recording):
            code, _, err = run_cli(["launch", "--family", "qwen", "--model", "q2_0", "--plan", "--output", "json"])
        assert code == 0, err
        assert seen[-1].replica_family is None                       # no replicas: the catalog seeds nothing


def test_backend_together_with_named_replicas_is_refused():
    with Home():
        code, out, err = run_cli(["launch", "--family", "qwen", "--model", "q2_0", "--backend", "amd",
                                  "--replicas", "cuda:0|hip:0", "--plan", "--output", "json"])
    assert code == 2
    assert "cannot be used together" in (json.loads(out).get("error", {}).get("message", "") if out.strip().startswith("{") else err)


def test_backend_with_a_plain_replica_count_is_not_refused():
    with Home():
        code, out, err = run_cli(["launch", "--family", "qwen", "--model", "q2_0", "--backend", "auto",
                                  "--replicas", "2", "--plan", "--output", "json"])
    assert code == 0, err                                            # a count names no family: --backend still applies to every replica
    assert "cannot be used together" not in out + err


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
