"""#9691: engine_binary() resolves relative STRATA_SYCL_BIN from the checkout root
(engine/sycl/serve/strata-sycl.sh -> parents[3]), matching strata-sycl.sh, with fallback
to engine/ (parents[2]) for older layouts.

    python -m unittest serve.test_engine_binary
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve.server_parts import engines


class EngineBinary(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.checkout = Path(self.tmp.name) / "Strata"
        self.script = self.checkout / "engine" / "sycl" / "serve" / "strata-sycl.sh"
        self.script.parent.mkdir(parents=True)
        self.script.write_text("#!/bin/sh\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _call(self, cfg: dict | None = None) -> str:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_SYCL_BIN", None)
            return engines.engine_binary(str(self.script), cfg)

    def test_default_sycl_bin_resolves_from_checkout_root(self):
        binary = self.checkout / "build-sycl-aot" / "strata"
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"engine")
        self.assertEqual(Path(self._call()), binary.resolve())

    def test_explicit_engine_relative_sycl_bin_resolves_from_checkout_root(self):
        binary = self.checkout / "engine" / "build-sycl-aot" / "strata"
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"engine")
        cfg = {"env": {"STRATA_SYCL_BIN": "engine/build-sycl-aot/strata"}}
        self.assertEqual(Path(self._call(cfg)), binary.resolve())

    def test_checkout_root_beats_legacy_engine_base_when_both_exist(self):
        root_bin = self.checkout / "build-sycl-aot" / "strata"
        legacy_bin = self.checkout / "engine" / "build-sycl-aot" / "strata"
        root_bin.parent.mkdir(parents=True)
        legacy_bin.parent.mkdir(parents=True)
        root_bin.write_bytes(b"root-engine")
        legacy_bin.write_bytes(b"legacy-engine")
        self.assertEqual(Path(self._call()), root_bin.resolve())

    def test_falls_back_to_legacy_engine_base(self):
        legacy_bin = self.checkout / "engine" / "build-sycl-aot" / "strata"
        legacy_bin.parent.mkdir(parents=True)
        legacy_bin.write_bytes(b"legacy-engine")
        self.assertEqual(Path(self._call()), legacy_bin.resolve())

    def test_missing_binary_returns_launcher(self):
        self.assertEqual(self._call(), str(self.script))


if __name__ == "__main__":
    unittest.main()
