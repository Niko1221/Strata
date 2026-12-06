"""The disk warning follows what an own-file launch will actually download."""
from unittest import mock

from strata_cli.launch import cmd, settings
from strata_control import qwen4_family
from tests.terminal.launch_support import HW_24, Home, catalog

FAMILY = "qwen4-35b-a3b"


def test_own_model_with_no_download_has_no_download_space_warning():
    with Home() as home:
        model = home.base / "Qwen4-35B-A3B-Balanced.strata"
        model.write_bytes(b"local model fixture")
        (home.base / qwen4_family.PLE_FILES["Q4"]).write_bytes(b"local PLE fixture")
        s = settings.LaunchSettings(family=FAMILY, model="Balanced", model_path=str(model), ple="q4", vision="off", mtp="off")
        with mock.patch.object(cmd, "_disk_free", return_value=1.0):
            _, notes = cmd.apply_defaults(s, catalog(HW_24))
        assert not any(n.text.startswith("The download is") for n in notes)


def test_own_model_with_missing_ple_is_not_described_as_a_download():
    with Home() as home:
        model = home.base / "Qwen4-35B-A3B-Balanced.strata"
        model.write_bytes(b"local model fixture")
        # No PLE fixture exists: setup refuses the missing own file instead of downloading it.
        s = settings.LaunchSettings(family=FAMILY, model="Balanced", model_path=str(model), vision="off", mtp="off")
        with mock.patch.object(cmd, "_disk_free", return_value=1.0):
            _, notes = cmd.apply_defaults(s, catalog(HW_24))
        assert not any(n.text.startswith("The download is") for n in notes)


def test_a_new_model_still_warns_when_the_download_will_not_fit():
    with Home():
        s = settings.LaunchSettings(family=FAMILY, model="Balanced", vision="off", mtp="off")
        with mock.patch.object(cmd, "_disk_free", return_value=1.0):
            _, notes = cmd.apply_defaults(s, catalog(HW_24))
        assert any(n.text.startswith("The download is") for n in notes)


def test_mac_keeps_its_space_warning_for_conversion():
    with Home() as home:
        model = home.base / "Qwen4-35B-A3B-Balanced.strata"
        model.write_bytes(b"local model fixture")
        s = settings.LaunchSettings(family=FAMILY, model="Balanced", model_path=str(model), vision="off", mtp="off")
        hw = {**HW_24, "mac": True, "gpus": [{"index": 0, "name": "Apple M3", "vendor": "apple", "unified_gb": 64, "usable": True}]}
        with mock.patch.object(cmd, "_disk_free", return_value=1.0):
            _, notes = cmd.apply_defaults(s, catalog(hw))
        assert any(n.text.startswith("The download is") for n in notes)
