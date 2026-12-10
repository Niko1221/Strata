"""Qwen4 GGUF keeps an explicitly requested MTP confidence at engine start."""

from pathlib import Path

from serve import server
from strata_cli.launch.runner import derive_config
from strata_cli.launch.settings import LaunchSettings, settings_from_pairs
from strata_control import qwen4_family, tune_knobs


def cfg_for(rt: Path) -> dict:
    return {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite",
            "model_name": "qwen4-35b-a3b-ud-q4_k_xl", "drafting": "mtp",
            "qwen4_mtp": str(rt), "qwen4_mtp_mode": "on", "qwen4_mtp_spec": 3,
            "args": ["--native", "model.gguf", "--spec", "2", "--max-context", "32768"]}


def value(args, flag):
    return args[args.index(flag) + 1] if flag in args else None


def test_explicit_and_default_confidence_at_real_server_boundary(tmp_path):
    rt = tmp_path / "mtp-rt"
    rt.mkdir()
    (rt / "dense.bin").write_bytes(b"runtime")
    cfg = cfg_for(rt)
    assert value(server.engine_args(cfg, announce=False), "--spec-min-p") == "0.5"
    cfg["user_args"] = ["--spec-min-p", "0.35"]
    args = server.engine_args(cfg, announce=False)
    assert value(args, "--spec-min-p") == "0.35"
    assert args.count("--spec-min-p") == 1
    assert value(args, "--mtp") == str(rt)
    assert value(args, "--spec") == "3"
    cfg["qwen4_mtp_mode"] = "auto"
    cfg["drafting"] = "auto"
    assert value(server.engine_args(cfg, announce=False), "--spec-min-p") == "0.35"
    cfg["qwen4_mtp_mode"] = "off"
    assert "--spec-min-p" not in server.engine_args(cfg, announce=False)


def test_cli_choice_wins_and_no_runtime_does_not_restore_the_flag(tmp_path):
    rt = tmp_path / "mtp-rt"
    rt.mkdir()
    (rt / "dense.bin").write_bytes(b"runtime")
    base = cfg_for(rt)
    base["user_args"] = ["--spec-min-p", "0.35"]
    settings = LaunchSettings(family=qwen4_family.FAMILY, extra=settings_from_pairs(["spec-min-p=0.25"]))
    cfg = derive_config(base, settings, bool_flags=tune_knobs.BOOL_FLAGS)
    assert value(server.engine_args(cfg, announce=False), "--spec-min-p") == "0.25"
    (rt / "dense.bin").unlink()
    args = server.engine_args(cfg, announce=False)
    assert "--mtp" not in args
    assert "--spec-min-p" not in args


def test_hand_edited_override_and_unrelated_flags(tmp_path):
    rt = tmp_path / "mtp-rt"
    rt.mkdir()
    (rt / "dense.bin").write_bytes(b"runtime")
    cfg = cfg_for(rt)
    cfg["args_written"] = list(cfg["args"]) + ["--spec-min-p", "0.5"]
    cfg["args"] += ["--spec-min-p", "0.4"]
    cfg["user_args"] = ["--spec-min-p", "0.35", "--threads", "4"]
    args = server.engine_args(cfg, announce=False)
    assert value(args, "--spec-min-p") == "0.4"
    assert value(args, "--threads") == "4"
