"""apply_choices must wire --draft <dflash GGUF> when --drafting dflash2 is asked for a Glimmer start.

Regression: the launch recorded "drafting": "dflash2" in the run config but never added --draft
to cfg["args"] (muse_kind.engine_args takes cfg["args"] as-is), so the engine ran draft=0.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_cli.launch.settings import LaunchSettings  # noqa: E402
from strata_cli.launch.runner import apply_choices, derive_config  # noqa: E402
from strata_control import glimmer_family as GF  # noqa: E402

DFLASH = "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
MODEL = "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"


def _cfg(tmp_path: Path) -> dict:
    model = tmp_path / MODEL
    model.write_bytes(b"x")
    return {"args": ["--model", str(model), "--ctx", "131072", "--parallel", "6", "--kv", "auto"],
            "arch": "muse-glimmer", "family": "glimmer", "drafting": "off"}


def _touch(tmp_path: Path, name: str) -> None:
    (tmp_path / name).write_bytes(b"x")


def test_drafting_dflash2_wires_draft(tmp_path):
    _touch(tmp_path, DFLASH)
    out = apply_choices(_cfg(tmp_path), LaunchSettings(family="glimmer", drafting="dflash2"))
    assert "--draft" in out["args"]
    assert out["args"][out["args"].index("--draft") + 1] == str(tmp_path / DFLASH)
    assert out[GF.DRAFT_CONFIG_KEY] == str(tmp_path / DFLASH)


def test_drafting_dflash2_without_file_stays_off(tmp_path):
    out = apply_choices(_cfg(tmp_path), LaunchSettings(family="glimmer", drafting="dflash2"))
    assert "--draft" not in out["args"]


def test_drafting_off_removes_draft(tmp_path):
    _touch(tmp_path, DFLASH)
    cfg = _cfg(tmp_path)
    cfg["args"] += ["--draft", str(tmp_path / DFLASH)]
    out = apply_choices(cfg, LaunchSettings(family="glimmer", drafting="off"))
    assert "--draft" not in out["args"]
    assert GF.DRAFT_CONFIG_KEY not in out


def test_drafting_auto_leaves_installed_args(tmp_path):
    _touch(tmp_path, DFLASH)
    out = apply_choices(_cfg(tmp_path), LaunchSettings(family="glimmer", drafting=None))
    assert "--draft" not in out["args"]


def test_mtp_off_blocks_drafting(tmp_path):
    _touch(tmp_path, DFLASH)
    out = apply_choices(_cfg(tmp_path), LaunchSettings(family="glimmer", drafting="dflash2", mtp="off"))
    assert "--draft" not in out["args"]


def test_launch_derive_config_wires_existing_sidecar(tmp_path):
    _touch(tmp_path, DFLASH)
    s = LaunchSettings(family="glimmer", drafting="dflash2", port=8080)
    out = derive_config(_cfg(tmp_path), s, bool_flags=frozenset())
    assert out["args"][out["args"].index("--draft") + 1] == str(tmp_path / DFLASH)
    assert out[GF.DRAFT_CONFIG_KEY] == str(tmp_path / DFLASH)


def test_launch_derive_config_off_clears_existing_draft(tmp_path):
    _touch(tmp_path, DFLASH)
    cfg = _cfg(tmp_path)
    cfg["args"] += ["--draft", str(tmp_path / DFLASH)]
    out = derive_config(cfg, LaunchSettings(family="glimmer", drafting="off", port=8080), bool_flags=frozenset())
    assert "--draft" not in out["args"]


def test_launch_derive_config_vision_off_clears_mmproj(tmp_path):
    mmproj = "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
    _touch(tmp_path, mmproj)
    cfg = _cfg(tmp_path)
    cfg["args"] += ["--mmproj", str(tmp_path / mmproj), "--vision-mode", "cpu"]
    cfg[GF.VISION_CONFIG_KEY] = str(tmp_path / mmproj)
    cfg[GF.VISION_DEVICE_KEY] = "cpu"
    out = derive_config(cfg, LaunchSettings(family="glimmer", vision="off", port=8080), bool_flags=frozenset())
    assert "--mmproj" not in out["args"]
    assert "--vision-mode" not in out["args"]
    assert GF.VISION_CONFIG_KEY not in out
    assert GF.VISION_DEVICE_KEY not in out
