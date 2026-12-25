"""describe_config reports DeepSeek-V4.1-Flash's picture reader (#10826).

DeepSeek-V4.1-Flash carries its picture reader as --mmproj FILE --vision-mode cpu|gpu, never a bare --vision, so describe_config
reported pictures as off. `strata launch --vision ...` then warned "Pictures could not be switched on" although the engine loaded
the reader, and desc_matches saw pictures off on every launch and ran setup again.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from strata_cli.launch import runner as R, settings as S
from tests.terminal.launch_support import HW_24, Home, catalog


def dsv41(**kw) -> S.LaunchSettings:
    return S.LaunchSettings(family="deepseek41", model="GSQ-RCO-IQ1_S", context=131072, **kw)


class Dsv41DescribePicturesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.home = Home().__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)
        self.cat = catalog(HW_24)
        cfg_dir = Path(self.home.env["STRATA_INSTALL_DIR"])
        cfg_dir.mkdir(parents=True, exist_ok=True)
        m_dir = self.home.base / "m"
        m_dir.mkdir(parents=True, exist_ok=True)
        model = m_dir / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S.gguf"
        self.mmproj = m_dir / "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
        for p in (model, self.mmproj):
            p.write_bytes(b"x")
        self.path = cfg_dir / "strata-dsv41-gsq-rco-iq1_s.json"
        self.base = {"exe": "component:strata-dsv41", "arch": "deepseek41", "model_name": "dsv41-gsq-rco-iq1_s",
                     "args": ["--model", str(model), "--max-context", "131072", "--parallel", "1"]}

    def describe(self, *extra: str) -> dict:
        self.path.write_text(json.dumps({**self.base, "args": [*self.base["args"], *extra]}), encoding="utf-8")
        return self.cat.strata.describe_config(self.path)

    def test_without_mmproj_pictures_are_off(self) -> None:
        desc = self.describe()
        self.assertEqual(desc["images"], "off")
        self.assertTrue(R.desc_matches(desc, dsv41(vision="off")))

    def test_vision_off_as_setup_writes_it_is_off(self) -> None:
        desc = self.describe("--vision", "off")                    # dsv41_fit.launch_plan with pictures off: no --mmproj, --vision off
        self.assertEqual(desc["images"], "off")
        self.assertTrue(R.desc_matches(desc, dsv41(vision="off")))
        self.assertFalse(R.desc_matches(desc, dsv41(vision="on")))

    def test_mmproj_reports_the_installed_device(self) -> None:
        for mode in ("cpu", "gpu"):
            desc = self.describe("--mmproj", str(self.mmproj), "--vision-mode", mode, "--vision-resident")
            self.assertEqual(desc["images"], mode)
            self.assertTrue(R.desc_matches(desc, dsv41(vision="on")))
            self.assertTrue(R.desc_matches(desc, dsv41(vision=mode)))
            self.assertFalse(R.desc_matches(desc, dsv41(vision="off")))
        self.assertFalse(R.desc_matches(self.describe("--mmproj", str(self.mmproj), "--vision-mode", "cpu"), dsv41(vision="gpu")))

    def test_mmproj_without_a_device_is_on(self) -> None:
        self.assertEqual(self.describe("--mmproj", str(self.mmproj))["images"], "on")

    def test_launch_no_longer_warns_when_the_reader_is_installed(self) -> None:
        for args, warned in ((("--mmproj", str(self.mmproj), "--vision-mode", "gpu"), False), ((), True)):
            self.describe(*args)
            r = R.Runner.__new__(R.Runner)
            r.s, r._catalog, r.notices, r.emit = dsv41(vision="on"), self.cat, [], lambda *a, **k: None
            r.is_inkling = lambda: False
            r.check_pictures(self.path)
            self.assertEqual(bool(r.notices), warned)


if __name__ == "__main__":
    unittest.main()
