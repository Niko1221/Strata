"""Loop adapter resolution and plan accounting for local Qwen4 GGUF folders (#12952)."""
import argparse
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import setup
from strata_control import qwen4_family
from tools import strata_mcp

_FAKE_BYTES = b"adapter"
_FAKE_PIN = (len(_FAKE_BYTES), hashlib.sha256(_FAKE_BYTES).hexdigest())


class OwnLoopAdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.own = self.root / "own"
        self.own.mkdir()
        self.data = self.root / "data"
        self.managed = self.data / "models" / qwen4_family.FAMILY
        self.args = argparse.Namespace(gguf_dir=str(self.own), gguf_file=[])
        pin_patch = mock.patch.dict(qwen4_family.FILES, {qwen4_family.LOOP_FILE: _FAKE_PIN})
        pin_patch.start()
        self.addCleanup(pin_patch.stop)

    def test_missing_adapter_fetches_into_managed_data_folder(self):
        fetched = self.managed / qwen4_family.LOOP_FILE
        with mock.patch.object(setup, "qwen4_fetch", return_value=fetched) as fetch:
            got = setup.qwen4_gguf_loop_file(self.args, self.own, True, self.data, None)
        self.assertEqual(got, fetched)
        fetch.assert_called_once_with(self.args, qwen4_family.LOOP_FILE, self.managed, False)
        self.assertEqual(list(self.own.iterdir()), [])

    def test_existing_adapter_beside_local_gguf_is_reused_without_fetch(self):
        local = self.own / qwen4_family.LOOP_FILE
        local.write_bytes(_FAKE_BYTES)
        with mock.patch.object(setup, "qwen4_fetch") as fetch:
            got = setup.qwen4_gguf_loop_file(self.args, self.own, True, self.data, None)
        self.assertEqual(got, local)
        fetch.assert_not_called()

    def test_existing_managed_adapter_is_verified_and_reused(self):
        self.managed.mkdir(parents=True)
        cached = self.managed / qwen4_family.LOOP_FILE
        cached.write_bytes(_FAKE_BYTES)
        with mock.patch.object(setup, "qwen4_have", return_value=True), \
             mock.patch.object(setup, "qwen4_verify") as verify, \
             mock.patch.object(setup, "qwen4_fetch") as fetch:
            got = setup.qwen4_gguf_loop_file(self.args, self.own, True, self.data, None)
        self.assertEqual(got, cached)
        verify.assert_called_once_with(cached, qwen4_family.LOOP_FILE, False)
        fetch.assert_not_called()
        self.assertEqual(list(self.own.iterdir()), [])

    def test_missing_adapter_returns_none_when_fetch_fails(self):
        with mock.patch.object(setup, "qwen4_fetch", side_effect=SystemExit(1)) as fetch:
            got = setup.qwen4_gguf_loop_file(self.args, self.own, True, self.data, None)
        self.assertIsNone(got)
        fetch.assert_called_once_with(self.args, qwen4_family.LOOP_FILE, self.managed, False)


class OwnLoopPlanAccountingTests(unittest.TestCase):
    def _plan_download_gb(self, own: Path, data: Path, loop: str) -> float:
        family = qwen4_family.FAMILY
        model = "GSQ-RCO-IQ3_XXS"
        s = strata_mcp.Strata(data, Path(__file__).resolve().parent.parent)
        hw = {
            "ram_gb": 64.0,
            "disk_free_gb": 5000.0,
            "os": "Linux",
            "cpu": {"avx2": True, "name": "x"},
            "gpus": [{"index": 0, "name": "RTX 4090", "vendor": "nvidia", "vram_gb": 24.0, "usable": True, "arch": "86"}],
        }
        with mock.patch.object(s, "hardware", return_value=hw), \
             mock.patch.object(s, "disk_free", return_value=500.0), \
             mock.patch.object(s, "qwen4_visible", return_value=True), \
             mock.patch.object(qwen4_family, "loop_ready", return_value=True):
            plan, _args = strata_mcp.Tools(s).install_plan(
                family, model, None, "no", None, None, None, None, "auto", None, str(data),
                gguf_dir=str(own), loop=loop,
            )
        return plan["download_gb"]

    def test_plan_counts_missing_loop_adapter_only_when_requested(self):
        expected_gb = round(qwen4_family.size_of(qwen4_family.LOOP_FILE) / 1e9, 2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            own = root / "own"
            own.mkdir()
            data = root / "data"
            data.mkdir()
            pin_size = qwen4_family.size_of(qwen4_family.LOOP_FILE)

            # Loop on, adapter missing -> counts adapter size.
            self.assertEqual(self._plan_download_gb(own, data, "on"), expected_gb)
            # Loop off, adapter missing -> 0.0.
            self.assertEqual(self._plan_download_gb(own, data, "off"), 0.0)

            with mock.patch.dict(qwen4_family.FILES, {qwen4_family.LOOP_FILE: _FAKE_PIN}):
                # Adapter placed in managed data folder -> 0.0.
                managed = data / "models" / qwen4_family.FAMILY
                managed.mkdir(parents=True)
                adapter_managed = managed / qwen4_family.LOOP_FILE
                adapter_managed.write_bytes(_FAKE_BYTES)
                self.assertEqual(self._plan_download_gb(own, data, "on"), 0.0)
                adapter_managed.unlink()

                # Adapter placed beside local GGUF -> 0.0.
                (own / qwen4_family.LOOP_FILE).write_bytes(_FAKE_BYTES)
                self.assertEqual(self._plan_download_gb(own, data, "on"), 0.0)
            self.assertGreater(pin_size, 0)


if __name__ == "__main__":
    unittest.main()
