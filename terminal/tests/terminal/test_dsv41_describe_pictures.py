"""describe_config reports DeepSeek-V4.1-Flash's picture reader (#10826, PR #11692)."""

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

    def test_vision_off_is_off(self) -> None:
        desc = self.describe("--vision", "off")
        self.assertEqual(desc["images"], "off")
        self.assertTrue(R.desc_matches(desc, dsv41(vision="off")))
        self.assertFalse(R.desc_matches(desc, dsv41(vision="on")))

    def test_mmproj_reports_installed_device(self) -> None:
        for mode in ("cpu", "gpu"):
            desc = self.describe("--mmproj", str(self.mmproj), "--vision-mode", mode, "--vision-resident")
            self.assertEqual(desc["images"], mode)
            self.assertTrue(R.desc_matches(desc, dsv41(vision="on")))
            self.assertTrue(R.desc_matches(desc, dsv41(vision=mode)))
            self.assertFalse(R.desc_matches(desc, dsv41(vision="off")))
        self.assertFalse(R.desc_matches(self.describe("--mmproj", str(self.mmproj), "--vision-mode", "cpu"), dsv41(vision="gpu")))

    def test_mmproj_without_device_is_on(self) -> None:
        self.assertEqual(self.describe("--mmproj", str(self.mmproj))["images"], "on")


if __name__ == "__main__":
    unittest.main()
