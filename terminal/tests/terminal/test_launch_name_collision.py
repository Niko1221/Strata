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
    assert "--save-preset" in text and "--name" not in text      # the option `strata launch` has (it has no --name)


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
