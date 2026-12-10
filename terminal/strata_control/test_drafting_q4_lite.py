import struct
from unittest import mock

import pytest

from serve import server
from strata_control import drafting


@pytest.mark.parametrize("source", ["args", "user_args"])
@pytest.mark.parametrize("vocab", [[], ["--mtp", "/model/mtp"], ["--mtp-draft-vocab", "/model/subset.bin"]])
def test_custom_pack_reaches_cuda_engine(source, vocab):
    cfg = {"arch": "qwen4exp", "model_name": "Qwen4-35B-A3B-Q4_K", "backend": "cuda",
           "mtp": False, "args": [], "env": {"STRATA_DF2_HEAD": "native"}}
    cfg[source] = ["--draft", "dflash2", "--draft-model", "/model/q4.pack", "--spec", "4", *vocab]
    with mock.patch.object(drafting, "hardware_for", return_value=("cuda", ["sm_120"])):
        args = server.engine_args(cfg, announce=False)
    assert args.count("--draft") == args.count("--draft-model") == args.count("--spec") == 1
    assert args[args.index("--draft") + 1] == "dflash2"
    assert args[args.index("--draft-model") + 1] == "/model/q4.pack"
    assert args[args.index("--spec") + 1] == "4"
    assert args[args.index("--draft-fallback") + 1] == "none"
    if vocab:
        assert args[args.index(vocab[0]) + 1] == vocab[1]
    else:
        assert "--mtp" not in args and "--mtp-draft-vocab" not in args
    assert server.mtp_retry_args(cfg, None) is None
    assert server.nodraft_retry_args(cfg, None) is None


def test_named_drafter_on_shape_engine_uses_pinned_pack_and_default_subset(tmp_path):
    subset = tmp_path / "draft_vocab.bin"
    subset.write_bytes(bytes(4))
    cfg = {"exe": "component:strata-q4-lite", "drafting": "dflash2", "args": ["--draft-model", "q4.pack"]}
    with mock.patch.object(drafting, "shipped_vocab", return_value=subset):
        choice = drafting.apply(cfg, backend="cuda")
    assert choice.drafter == "dflash2"
    args = cfg["args"]
    assert args[args.index("--mtp-draft-vocab") + 1] == str(subset)
    assert args[args.index("--draft-model") + 1] == "q4.pack"
    assert int(args[args.index("--spec") + 1]) >= 2


def test_shape_engine_does_not_auto_select_flash_next_pack(tmp_path):
    cfg = {"exe": "component:strata-q4-lite", "model_name": "Qwen4-35B-A3B", "args": []}
    choice = drafting.apply(cfg, backend="cuda", data_dir=tmp_path)
    assert choice.drafter != "dflash2"
    assert "--draft-model" not in cfg["args"]


def test_arch_only_config_uses_relative_pinned_pack_metadata(tmp_path):
    metadata = b"cfg hidden 2048\ncfg taps 19,23,27,31,35\nend\n"
    (tmp_path / "q4.pack").write_bytes(struct.pack("<4sII", b"DF2P", 1, len(metadata)) + metadata)
    cfg = {"arch": "qwen4exp", "cwd": str(tmp_path), "drafting": "dflash2", "args": ["--draft-model", "q4.pack"]}
    assert drafting.apply(cfg, backend="cuda").drafter == "dflash2"
    assert cfg["args"][cfg["args"].index("--draft-model") + 1] == "q4.pack"


@pytest.mark.parametrize("mode", ["off", "mtp"])
def test_switch_away_from_pinned_drafter(mode):
    cfg = {"geometry": "q4_lite", "drafting": mode, "args": ["--draft", "dflash2", "--draft-model", "q4.pack", "--mtp", "rt"]}
    assert drafting.apply(cfg, backend="cuda").drafter == mode
    assert "--draft-model" not in cfg["args"] and "--draft" not in cfg["args"]
    assert ("--mtp" in cfg["args"]) == (mode == "mtp")


def test_custom_pack_reaches_hip_engine_on_measured_amd_card():
    cfg = {"arch": "qwen4exp", "model_name": "Qwen4-35B-A3B-UD-Q5_K_M", "backend": "hip", "drafting": "dflash2",
           "mtp": False, "args": ["--draft", "dflash2", "--draft-model", "/model/q4.pack"], "env": {"STRATA_DF2_HEAD": "native"}}
    with mock.patch.object(drafting, "hardware_for", return_value=("hip", ["gfx1201"])):
        args = server.engine_args(cfg, announce=False)
    assert args[args.index("--draft") + 1] == "dflash2"
    assert args[args.index("--draft-model") + 1] == "/model/q4.pack"


@pytest.mark.parametrize("archs", [["gfx1151"], ["gfx1200"], []])
def test_other_amd_cards_keep_the_mtp(archs):
    cfg = {"arch": "qwen4exp", "model_name": "Qwen4-35B-A3B-UD-Q5_K_M", "backend": "hip", "drafting": "dflash2",
           "args": ["--draft", "dflash2", "--draft-model", "/model/q4.pack"]}
    choice = drafting.apply(cfg, backend="hip", archs=archs)
    assert (choice.drafter, choice.note) == ("mtp", drafting.NOT_THIS_CARD)
    assert "--draft-model" not in cfg["args"]


def test_strata_tier_on_amd_keeps_the_mtp():
    cfg = {"exe": "component:strata-q4-lite", "drafting": "dflash2", "args": ["--draft-model", "q4.pack"]}
    choice = drafting.apply(cfg, backend="hip", archs=["gfx1201"])
    assert choice.drafter == "mtp"
