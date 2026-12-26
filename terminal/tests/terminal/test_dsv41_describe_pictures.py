"""describe_config reports DeepSeek-V4.1-Flash's picture reader (#10826).

DeepSeek-V4.1-Flash carries its picture reader as --mmproj FILE --vision-mode cpu|gpu, never a bare --vision, so describe_config
reported pictures as off. `strata launch --vision ...` then warned "Pictures could not be switched on" although the engine loaded
the reader, and desc_matches saw pictures off on every launch and ran setup again.

The server also finds the reader in the config's dsv41_mmproj and in a pack's own vision tower, and accepts pictures only when
DsPictures.from_config makes a reader and the engine arguments keep it: describe_config now asks the same functions.
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from unittest import mock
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

    def describe(self, *extra: str, **keys) -> dict:
        self.path.write_text(json.dumps({**self.base, "args": [*self.base["args"], *extra], **keys}), encoding="utf-8")
        return self.cat.strata.describe_config(self.path)

    def server_takes_pictures(self) -> bool:
        """What the server decides for the config on disk: a DsPictures reader, and an engine start that keeps the tower."""
        from serve import ds_pictures, dsv41_kind
        cfg = json.loads(self.path.read_text(encoding="utf-8"))
        if ds_pictures.DsPictures.from_config(cfg) is None:
            return False
        eff = dsv41_kind.engine_args(cfg, announce=False)
        return ds_pictures.vision_wanted(eff) and any(f in eff for f in ("--mmproj", "--pack"))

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

    def test_reader_in_the_config_key_reports_its_device(self) -> None:
        # setup writes dsv41_mmproj + dsv41_vision_device; the server adds --mmproj FILE --vision-mode from them
        for mode in ("cpu", "gpu"):
            desc = self.describe(dsv41_mmproj=str(self.mmproj), dsv41_vision_device=mode)
            self.assertEqual(desc["images"], mode)
            self.assertTrue(R.desc_matches(desc, dsv41(vision=mode)))
            self.assertFalse(R.desc_matches(desc, dsv41(vision="off")))
        self.assertEqual(self.describe(dsv41_mmproj=str(self.mmproj))["images"], "on")

    def test_reader_only_beside_the_model_is_off_as_the_server_reports(self) -> None:
        # the engine is given the neighbouring mmproj, but DsPictures.from_config reads only the key and --mmproj: the server
        # makes no picture reader and reports images off, so the description says off too
        self.assertEqual(self.describe()["images"], "off")
        self.assertFalse(self.server_takes_pictures())

    def test_app_switch_and_vision_off_win_over_any_reader(self) -> None:
        self.assertEqual(self.describe("--mmproj", str(self.mmproj), "--vision-mode", "gpu", ui_vision_enabled=False)["images"], "off")
        self.assertEqual(self.describe(dsv41_mmproj=str(self.mmproj), dsv41_vision_device="cpu", ui_vision_enabled=False)["images"], "off")
        self.assertEqual(self.describe("--vision", "off", dsv41_mmproj=str(self.mmproj))["images"], "off")

    def test_pack_with_its_own_vision_tower(self) -> None:
        pack = self.home.base / "pack"
        pack.mkdir()
        self.base["args"] = ["--pack", str(pack), "--max-context", "131072"]
        (pack / "ds4.txt").write_text("vision.num_hidden_layers 0\n", encoding="utf-8")
        self.assertEqual(self.describe()["images"], "off")
        (pack / "ds4.txt").write_text("vision.num_hidden_layers 24\nimage_token_id 128815\n", encoding="utf-8")
        self.assertEqual(self.describe()["images"], "on")
        self.assertEqual(self.describe("--vision", "off")["images"], "off")

    def test_description_agrees_with_the_server_for_every_case(self) -> None:
        cases = [((), {}), (("--vision", "off"), {}), (("--mmproj", str(self.mmproj)), {}),
                 (("--mmproj", str(self.mmproj), "--vision-mode", "cpu"), {}),
                 ((), {"dsv41_mmproj": str(self.mmproj), "dsv41_vision_device": "gpu"}),
                 (("--vision", "off"), {"dsv41_mmproj": str(self.mmproj)}),
                 (("--mmproj", str(self.mmproj)), {"ui_vision_enabled": False})]
        for extra, keys in cases:
            with self.subTest(extra=extra, keys=keys):
                self.assertEqual(self.describe(*extra, **keys)["images"] != "off", self.server_takes_pictures())

    def cases_with_server_answer(self) -> list[tuple[dict, str]]:
        m = str(self.home.base / "m" / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S.gguf")
        mm = str(self.mmproj)
        return [({"args": ["--model", m]}, "off"),
                ({"args": ["--model", m], "dsv41_mmproj": mm, "dsv41_vision_device": "gpu"}, "gpu"),
                ({"args": ["--model", m, "--mmproj", mm, "--vision-mode", "cpu"]}, "cpu"),
                ({"args": ["--model", m, "--mmproj", mm, "--vision", "off"]}, "off"),
                ({"args": ["--model", m, "--mmproj", mm], "ui_vision_enabled": False}, "off")]

    def test_run_as_a_script_from_tools(self) -> None:
        # strata_mcp.py runs as a script (sys.path[0] = tools/): serve/ must still be found from self.src, not fall back
        root = Path(__file__).resolve().parents[2]
        code = ("import json,sys; sys.path[0] = sys.argv[1]; import strata_mcp; st = strata_mcp.Strata(sys.argv[2], src=sys.argv[3]); "
                "print(json.dumps([st.dsv41_images(c) for c in json.loads(sys.argv[4])]))")
        cases = self.cases_with_server_answer()
        out = subprocess.run([sys.executable, "-c", code, str(root / "tools"), str(self.home.base), str(root), json.dumps([c for c, _ in cases])],
                             cwd=str(self.home.base), capture_output=True, text=True, env={k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"})
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout.strip().splitlines()[-1]), [want for _, want in cases])

    def test_fallback_without_serve_follows_the_same_rules(self) -> None:
        with mock.patch.dict(sys.modules, {"serve": None}):
            for cfg, want in self.cases_with_server_answer():
                with self.subTest(cfg=cfg):
                    self.assertEqual(self.cat.strata.dsv41_images(cfg), want)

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
