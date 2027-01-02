"""Pinned Qwen4 GGUF files resolve the same way in scan and launch."""

from pathlib import Path
from unittest import mock

import pytest
from strata_cli.launch.catalog import Catalog
from strata_control import model_scan, models, qwen4_family as q4
from tests.terminal.launch_support import HW_12, Home, run_cli
from tests.terminal.test_own_files import gguf_bytes

_BUILDS = ("UD-Q4_K_XL", "UD-IQ4_XS")


@pytest.fixture(params=_BUILDS)
def build(request):
    return request.param


def _small_contents() -> tuple[bytes, bytes]:
    return gguf_bytes(["IQ4_NL", "Q8_0"]), gguf_bytes(["IQ4_NL", "Q8_0"], metadata=False)


@pytest.fixture(autouse=True)
def small_pins(monkeypatch):
    original = q4.gguf_files
    contents = _small_contents()
    def small_files(build=None):
        files = original(build)
        if build in _BUILDS:
            for role, data in zip(("shard1", "shard2"), contents):
                name, _size, sha = files[role]
                files[role] = (name, len(data), sha)
        return files
    monkeypatch.setattr(q4, "gguf_files", small_files)
    monkeypatch.setattr(
        models,
        "_QWEN4_HEADERS",
        {b: (4, 132, frozenset({"IQ4_NL", "Q8_0"})) for b in _BUILDS},
        raising=False,
    )


def files_in(folder: Path, build: str = "UD-Q4_K_XL") -> list[Path]:
    paths = []
    for i, data in enumerate(_small_contents(), 1):
        path = folder / f"Qwen4-35B-A3B-{build}-{i:05d}-of-00002.gguf"
        path.write_bytes(data)
        paths.append(path)
    return paths


def test_scan_and_import_recognize_pinned_qwen4_set(tmp_path, build):
    files_in(tmp_path, build)
    scan = model_scan.scan(tmp_path)
    assert any(b["family"] == q4.FAMILY and b["model"] == build and b["can_start"] for b in scan["builds"])
    plan = models.plan_import(str(tmp_path))
    assert plan["issues"] == []
    assert (plan["candidate_selection"]["family"], plan["candidate_selection"]["model"]) == (q4.FAMILY, build)


def test_missing_or_different_shard_is_not_accepted(tmp_path, build):
    paths = files_in(tmp_path, build)
    paths[1].unlink()
    assert models.plan_import(str(tmp_path))["issues"]
    for idx in (0, 1):
        paths = files_in(tmp_path, build)
        with paths[idx].open("ab") as f:
            f.write(b"\x00")
        plan = models.plan_import(str(tmp_path))
        assert plan["issues"]
        assert plan["candidate_selection"] is None


def test_wrong_architecture_remains_rejected(tmp_path, build):
    paths = files_in(tmp_path, build)
    with paths[0].open("r+b") as f:
        data = f.read(2048)
        f.seek(0)
        f.write(data.replace(b"qwen4exp", b"bad_arch"))
    assert models.plan_import(str(tmp_path))["issues"]


def test_unexpected_expert_format_is_not_selected(tmp_path, build):
    paths = files_in(tmp_path, build)
    inspect = models.inspect_metadata
    def other_expert(path):
        info = inspect(path)
        if path == paths[0]:
            info["expert_tensor_types"] = {"IQ2_S": 1}
        return info
    with mock.patch.object(models, "inspect_metadata", side_effect=other_expert):
        plan = models.plan_import(str(tmp_path))
    assert plan["issues"]
    assert plan["candidate_selection"] is None


def test_same_size_other_fingerprint_is_rejected(tmp_path, monkeypatch, build):
    files_in(tmp_path, build)
    monkeypatch.setitem(models._QWEN4_HEADERS, build, (4, 133, frozenset({"IQ4_NL", "Q8_0"})))
    plan = models.plan_import(str(tmp_path))
    assert plan["issues"]
    assert plan["candidate_selection"] is None


@pytest.mark.parametrize("pick_first", [False, True])
def test_launch_plan_infers_family_from_pinned_files(tmp_path, build, pick_first):
    paths = files_in(tmp_path, build)
    with Home(), mock.patch.object(Catalog, "hardware", return_value=HW_12):
        code, out, err = run_cli(["launch", "--model-path", str(paths[0] if pick_first else tmp_path), "--context", "64k", "--plan", "--no-tui"])
    assert code == 0, err or out
    assert f"Qwen4-35B-A3B {build}" in out


def test_other_model_set_is_not_silently_selected(tmp_path, build):
    paths = files_in(tmp_path, build)
    (tmp_path / "other.gguf").write_bytes(gguf_bytes(["IQ4_NL", "Q8_0"]))
    plan = models.plan_import(str(tmp_path))
    assert "multiple_model_groups" in plan["issues"]
    chosen = models.plan_import(str(paths[0]))
    assert chosen["issues"] == []
    assert chosen["candidate_selection"]["model"] == build


def test_excluded_trunk40_does_not_break_published_pair_recognition(tmp_path, build):
    files_in(tmp_path, build)
    (tmp_path / "trunk40.gguf").write_bytes(gguf_bytes(["IQ4_NL", "Q8_0"]))
    plan = models.plan_import(str(tmp_path))
    assert plan["issues"] == []
    assert (plan["candidate_selection"]["family"], plan["candidate_selection"]["model"]) == (q4.FAMILY, build)
    assert [f["name"] for f in plan["files"]] == [
        f"Qwen4-35B-A3B-{build}-00001-of-00002.gguf",
        f"Qwen4-35B-A3B-{build}-00002-of-00002.gguf",
    ]


def test_published_file_name_with_no_observed_experts_does_not_crash(tmp_path):
    name = "Qwen4-35B-A3B-Custom.gguf"
    path = tmp_path / name
    path.write_bytes(gguf_bytes(["IQ4_NL", "Q8_0"]))
    inspect = models.inspect_metadata

    def empty_experts(p):
        info = inspect(p)
        info["expert_tensor_types"] = {}
        return info

    with mock.patch.object(models, "inspect_metadata", side_effect=empty_experts), \
            mock.patch.object(q4, "build_for_shard1", return_value="CUSTOM-BUILD"), \
            mock.patch.object(models, "_QWEN4_HEADERS", {}):
        plan = models.plan_import(str(path))
    assert "missing_or_unexpected_expert_quantization" in plan["issues"]
