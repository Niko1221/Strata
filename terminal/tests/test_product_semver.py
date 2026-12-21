"""Release numbering must be valid SemVer and must not go backwards."""
import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "product_version", Path(__file__).resolve().parents[2] / "tools/bump_hakua_product_version.py"
)
versioning = importlib.util.module_from_spec(spec)
spec.loader.exec_module(versioning)


@pytest.mark.parametrize("value", [
    "0.4.1-beta.1", "1.0.0", "2.3.4-rc.12+build.001", "1.0.0-0.3.7",
    "0.4.0-preview.20261103.7",
])
def test_valid_semver(value):
    assert versioning.PRODUCT_RE.fullmatch(value)


@pytest.mark.parametrize("value", [
    "v0.4.1", "01.2.3", "1.02.3", "1.2.03", "1.2", "1.2.3-beta.01",
    "1.2.3-", "1.2.3+", "1.2.3-beta..1", "1.2.3-beta_1", "1.2.3-beta.\u0661",
])
def test_invalid_semver(value):
    assert versioning.PRODUCT_RE.fullmatch(value) is None


@pytest.mark.parametrize("current,channel,tags,expected", [
    ("0.4.0-preview.20261103.7", "beta", [], "0.4.1-beta.1"),
    ("0.4.1-beta.1", "beta", ["v0.4.1-beta.9"], "0.4.1-beta.10"),
    ("0.4.1-beta.1+test", "beta", [], "0.4.1-beta.2"),
    ("0.4.1-beta.9", "rc", [], "0.4.1-rc.1"),
    ("0.4.1-rc.1", "beta", [], "0.4.2-beta.1"),
    ("1.0.0", "beta", [], "1.0.1-beta.1"),
    ("1.0.0-beta.extra", "beta", [], "1.0.1-beta.1"),
])
def test_next_prerelease(current, channel, tags, expected):
    assert versioning.next_prerelease(channel, current, tags) == expected

@pytest.mark.parametrize(("label", "numeric"), [
    ("0.13.1", "0.13.1"),
    ("1.2.3-rc.1+build.7", "1.2.3"),
])
def test_release_numbers_move_together_without_relabelling_history(label, numeric):
    current = {
        "distribution": "unsigned-manual", "windows_qualified": True, "status": "released",
        "upstream": {"tag": "v0.2.36"}, "upstream_patch": {"tag": "v0.2.36.1"},
        "historical_releases": [{"tag": "v0.12.7"}],
    }
    updated = versioning.sync_manual_manifest(current, label)
    assert updated["product_version"] == updated["terminal_version"] == label
    assert updated["control_version"] == updated["engine_version"] == updated["engine_source_version"] == numeric
    assert updated["tag"] == "v" + label
    assert updated["assets"] == [
        f"Strata-{label}-windows-x64-setup.exe", f"Strata-{label}-windows-x64-portable.zip", "SHA256SUMS",
    ]
    assert updated["installer_names"] == updated["assets"][:1]
    assert updated["windows_qualified"] is False and updated["status"] == "unreleased"
    for key in ("upstream", "upstream_patch", "historical_releases"):
        assert current[key] == updated[key]
    pinned = dict(updated, windows_qualified=True)
    assert versioning.sync_manual_manifest(pinned, label) == pinned


def test_version_sync_preserves_signed_release_contracts():
    with pytest.raises(ValueError):
        versioning.sync_manual_manifest({"distribution": "signed"}, "0.13.1")
    with pytest.raises(ValueError):
        versioning.manual_fields("v0.13.1")
