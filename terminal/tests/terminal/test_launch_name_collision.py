"""A run config is named from the model and the context, so two different models can
resolve to the same file - a Qwen3.8-Flash-Next build and a Qwen4 build both at
UD-IQ4_XS 256K are both `ud-iq4_xs-256k.json` (#7911). The launch must refuse to write
over the other model's saved launch, and say the way out (`--name`)."""
from __future__ import annotations

from pathlib import Path

import pytest

from strata_cli.launch.runner import LaunchError, refuse_other_models_launch


PATH = Path("/state/launch/ud-iq4_xs-256k.json")


def test_a_launch_under_another_models_name_is_refused():
    previous = {"model_name": "qwen3.8-flash-next-unsloth-ud-iq4_xs"}
    cfg = {"model_name": "qwen4-35b-a3b-ud-iq4-xs"}
    with pytest.raises(LaunchError) as raised:
        refuse_other_models_launch(previous, cfg, PATH)
    text = str(raised.value)
    assert "qwen3.8-flash-next-unsloth-ud-iq4_xs" in text
    assert "qwen4-35b-a3b-ud-iq4-xs" in text
    assert "--name" in text


def test_the_same_model_may_reuse_its_own_name():
    # the normal case: launching the model you already launched keeps its
    # settings (API key, choices) on purpose
    previous = {"model_name": "qwen4-35b-a3b-ud-iq4-xs"}
    cfg = {"model_name": "qwen4-35b-a3b-ud-iq4-xs"}
    refuse_other_models_launch(previous, cfg, PATH)


def test_a_first_launch_and_an_unreadable_earlier_one_are_left_alone():
    refuse_other_models_launch(None, {"model_name": "qwen4-35b-a3b-ud-iq4-xs"}, PATH)
    refuse_other_models_launch({}, {"model_name": "x"}, PATH)
    refuse_other_models_launch({"other": 1}, {"model_name": "x"}, PATH)


def test_shared_quant_and_context_keep_separate_launches(tmp_path, monkeypatch):
    from strata_cli.launch import runner
    from strata_cli.launch.catalog import Catalog
    from strata_cli.launch.settings import LaunchSettings

    monkeypatch.setattr(runner, "launch_dir", lambda create: tmp_path)
    catalog = Catalog()
    s = LaunchSettings(family="qwen4-35b-a3b", model="GSQ-RCO-IQ3_XXS", context=131072)
    original = "gsq-rco-iq3_xxs-128k"
    assert runner.launch_name_of(s, catalog) == original + "-a0ecd6"
    path = tmp_path / f"{original}.json"
    path.write_text('{"model_name":"qwen4-35b-a3b-gsq-rco-iq3_xxs"}')
    assert runner.launch_name_of(s, catalog) == original

    s.family = "glimmer"
    separate = original + "-4033af"
    assert runner.launch_name_of(s, catalog) == separate
    (tmp_path / f"{separate}.json").write_text('{"model_name":"glimmer-gsq-rco-iq3_xxs"}')
    path.unlink()
    assert runner.launch_name_of(s, catalog) == separate
    s.name = original
    assert runner.launch_name_of(s, catalog) == original


def test_long_custom_ids_keep_context_and_distinct_hashes(tmp_path, monkeypatch):
    from strata_cli.launch import runner
    from strata_cli.launch.settings import LaunchSettings

    monkeypatch.setattr(runner, "launch_dir", lambda create: tmp_path)
    s = LaunchSettings(family="qwen", model="IQ3_S", context=131072, custom_id="custom-" + "a" * 50)
    first = runner.launch_name_of(s)
    s.custom_id += "-2"
    second = runner.launch_name_of(s)
    assert len(first) == len(second) == 48
    assert first[:-6] == second[:-6] == "custom-" + "a" * 29 + "-128k-"
    assert first != second


def test_custom_context_creates_a_valid_serving_profile(tmp_path, monkeypatch):
    import json
    from strata_cli.launch import runner
    from strata_cli.launch.catalog import Catalog
    from strata_cli.launch.settings import LaunchSettings, parse_context
    from strata_control import profiles

    monkeypatch.setattr(runner, "launch_dir", lambda create=True: tmp_path)
    monkeypatch.setenv("STRATA_PROFILE_DIR", str(tmp_path / "사용자" / "profiles"))
    settings = LaunchSettings(family="glimmer", model="GSQ-RCO-IQ3_XXS", context=parse_context("12345"),
                              port=8080, parallel=1)
    launch = runner.Runner(settings, catalog=Catalog())
    config = tmp_path / "run.json"
    config.write_text(json.dumps({"exe": "test-engine", "tokenizer": "test-tokenizer", "args": []}),
                      encoding="utf-8")

    launch.ensure_profile(config)

    assert launch.profile == "launch-gsq-rco-iq3_xxs-12-345k-4033af"
    assert profiles.load(launch.profile)[0]["source_config"] == str(config.resolve())
