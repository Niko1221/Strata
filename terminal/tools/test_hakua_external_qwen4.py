"""A Q4 Lite model can live on another volume from Strata storage."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import setup  # noqa: E402
from serve import server  # noqa: E402
from strata_control import qwen4_family as family  # noqa: E402


def header(*names):
    return SimpleNamespace(
        metadata={"general.architecture": "qwen4exp", "qwen4exp.expert_count": 256, "qwen4exp.block_count": 41},
        tensors=[SimpleNamespace(name=n) for n in names],
    )


def test_merged_model_uses_managed_storage(tmp_path):
    original = tmp_path / "outside" / "my Q4_K_M.gguf"
    original.parent.mkdir()
    original.write_bytes(b"untouched")
    data = tmp_path / "Strata-data"
    prepared = data / "models" / "custom" / "trunk40.gguf"
    full = header("blk.0.attn_qkv_gate.weight", "blk.40.ffn_gate.weight", "per_layer_token_embd.weight")
    with mock.patch("gguf_reader.GGUFFile", return_value=full), \
            mock.patch.object(setup, "qwen4_gguf_prepare", return_value=prepared) as split:
        trunk, ple, pack = setup.qwen4_local_files([original], data, "custom")
    assert (trunk, ple, pack) == (prepared, original, data / "packs" / "custom")
    split.assert_called_once_with(prepared.parent, original, pack, keep_geometry=True)
    assert list(original.parent.iterdir()) == [original]
    assert original.read_bytes() == b"untouched"


def test_old_split_header_uses_matching_ple(tmp_path):
    original = tmp_path / "model.gguf"
    original.touch()
    trunk = tmp_path / "model-trunk40.gguf"
    trunk.touch()
    headers = {trunk: header("blk.39.attn_q.weight"), original: header("per_layer_token_embd.weight")}
    with mock.patch("gguf_reader.GGUFFile", side_effect=headers.__getitem__), \
            mock.patch.object(setup, "qwen4_pack_trunk") as prepare:
        selected, ple, pack = setup.qwen4_local_files([trunk], tmp_path / "Strata-data", "MyModel")
    assert (selected, ple) == (trunk, original)
    prepare.assert_called_once_with(trunk, pack)


@pytest.mark.parametrize("folder", ["", "ngram", "different-volume"])
def test_gsq_table_with_model_prefix_or_saved_path(tmp_path, folder, monkeypatch):
    source = tmp_path / "external" / "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-trunk40.gguf"
    source.parent.mkdir()
    source.touch()
    parent = tmp_path / folder if folder == "different-volume" else source.parent / folder
    parent.mkdir(exist_ok=True)
    table = parent / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"
    table.touch()
    monkeypatch.setattr(setup, "home", lambda: tmp_path)
    if folder == "different-volume":
        (tmp_path / "strata-saved.json").write_text(json.dumps({"args": [
            "--native", str(source), "--ple-gguf", str(table)]}))
    headers = {source: header("blk.39.attn_q.weight"), table: header("per_layer_token_embd.weight")}
    with mock.patch("gguf_reader.GGUFFile", side_effect=headers.__getitem__), \
            mock.patch.object(setup, "qwen4_pack_trunk"):
        assert setup.qwen4_local_files([source], tmp_path / "data", "custom")[:2] == (source, table)


def test_missing_ple_fails_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "home", lambda: tmp_path)
    with mock.patch("gguf_reader.GGUFFile", return_value=header("blk.0.attn_q.weight")), \
            mock.patch.object(setup, "fail", side_effect=ValueError("missing PLE")), pytest.raises(ValueError, match="PLE"):
        setup.qwen4_local_files([tmp_path / "model.gguf"], tmp_path / "Strata-data", "test")
    assert not (tmp_path / "Strata-data").exists()


@pytest.mark.parametrize("ambient,saved,expected", [(None, None, "1"), ("0", None, "0"), ("1", "0", "0"), ("0", "1", "1")])
def test_lightcone_on_unless_overridden(ambient, saved, expected, monkeypatch):
    key = "STRATA_HP_LIGHTCONE"
    monkeypatch.delenv(key, raising=False)
    if ambient is not None:
        monkeypatch.setenv(key, ambient)
    cfg = {"arch": family.ARCH, "backend": "cuda", "args": [], "env": {} if saved is None else {key: saved}}
    assert server.child_env(cfg)[key] == expected


@pytest.mark.parametrize("mode,expected", [("on", "1"), ("off", "0"), ("auto", "0")])
def test_photon_kv_independent_from_lightcone(mode, expected):
    from strata_cli.launch import runner, settings
    base = {"arch": family.ARCH, "backend": "cuda", "args": [], "env": {"STRATA_PHOTON_KV": "0"}}
    options = settings.LaunchSettings(photon_kv=mode, hp_lightcone="on")
    cfg = runner.derive_config(base, options, bool_flags=frozenset())
    env = server.child_env(cfg)
    assert env["STRATA_PHOTON_KV"] == expected
    assert env["STRATA_HP_LIGHTCONE"] == "1"
    assert base["env"] == {"STRATA_PHOTON_KV": "0"}


@pytest.mark.parametrize("ambient,profile", [("auto", "off"), ("off", "on")])
def test_startup_respects_squeeze_opt_out(ambient, profile, monkeypatch):
    monkeypatch.setenv("STRATA_RAM_SQUEEZE", ambient)
    monkeypatch.setenv("STRATA_FAKE_SQUEEZE", "5,18")
    cfg = {"env": {"STRATA_RAM_SQUEEZE": profile}}
    assert not server.startup_squeeze(cfg, 4.5)["ran"]
