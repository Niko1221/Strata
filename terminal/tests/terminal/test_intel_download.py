"""Models for an Intel Arc card are downloaded (0.2.25): the GGUF families download from setup.py's pinned sources (fetch_gguf_shards, the step NVIDIA and AMD installs run) where their Arc route runs for
the pack (Linux every pack, Windows the gated ones: intel_app.QWEN_SYCL_WINDOWS_PACKS), Ling-3.2-Air, Inkling-2-Mini and Hy4-Flash through their own installs; a model without such a route keeps the
block with its words (intel_app.NO_DOWNLOAD).  What these tests pin:
  * intel_app.can_download for every family, pack and platform;
  * fetch_gguf_shards (moved out of main() step 5): downloads what is missing from the pinned URL, skips finished shards, links the original's shard 2 from a size that is already there;
  * setup.intel_download_gguf and intel_control_setup: the disk is checked first (nothing is downloaded when it does not fit), the RAM is said, the shards are fetched, then the pack and the run config as before;
  * the block stays for a pack that is not gated on a Windows Arc (with its words), and the Terminal's launcher runs the installer (setup --backend sycl) for a download and the prepared-files path otherwise.
Offline: nothing is downloaded, the download function is replaced."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
from strata_control import intel_app  # noqa: E402

A750 = {"vendor": "intel", "name": "Intel Arc A750", "vram_gb": 8.0, "usable": True, "index": 0}
WIN = types.SimpleNamespace(platform="win32")
LINUX = types.SimpleNamespace(platform="linux", path=sys.path)     # (adopt.py puts the tools folder on sys.path for a feed model)


class CanDownload(unittest.TestCase):
    def test_the_families_and_packs_that_download(self):
        win = lambda *a, **k: intel_app.can_download(*a, platform="win32", **k)       # noqa: E731
        lin = lambda *a, **k: intel_app.can_download(*a, platform="linux", **k)       # noqa: E731
        for pack, fam in (("IQ1_M", "coder"), ("IQ2_XS", "qwen"), ("IQ3_S", "qwen")):
            self.assertTrue(win(fam, pack), pack)                                       # the gated Windows packs
        for pack, fam in (("Q2_0", "qwen"), ("IQ3_XXS", "qwen"), ("IQ3_S", "swift"), ("IQ3_S", "unsloth"), ("UD-Q4_K_XL", "unsloth")):
            self.assertFalse(win(fam, pack), (fam, pack))                               # not gated on a Windows Arc: the block, with its words
            self.assertTrue(lin(fam, pack), (fam, pack))                                # Linux: every GGUF size
        self.assertFalse(lin("qwen4", "IQ2_XS", {"feed": True}))                        # a model of the signed feed has no source here
        self.assertTrue(win("ling-3.2-air", "SQ-96") and win("inkling-2-mini", "Q4") and lin("hy4-flash", "x"))      # their own installs download
        self.assertTrue(win("hy4-flash", "x"))                                          # Hy4.1-Flash has a Windows Intel route
        with mock.patch.object(intel_app, "HY4_SYCL_WINDOWS_SHIPPED", False):
            self.assertFalse(win("hy4-flash", "x"))                                     # no Windows Intel Hy4 engine: nothing to download for
        with mock.patch.object(intel_app, "QWEN_SYCL_WINDOWS_SHIPPED", False):
            self.assertFalse(win("coder", "IQ1_M"))
        self.assertFalse(intel_app.can_download("qwen", "IQ2_XS", platform="darwin"))


class Fetch(unittest.TestCase):
    def test_only_the_missing_shards_download_and_shard_2_is_shared(self):
        fam = setup.FAMILIES["qwen"]
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            models = t / "models"
            other = models / "iq3_s"
            other.mkdir(parents=True)
            donor = other / setup.model_file(setup.FAMILIES["qwen"], "IQ3_S", 2)
            donor.write_bytes(b"shard two")
            setup.mark(donor)
            folder = models / "iq2_xs"
            folder.mkdir()
            shards = [folder / setup.model_file(fam, "IQ2_XS", i) for i in range(1, setup.model_shards(fam, "IQ2_XS") + 1)]
            asked = []

            def fake_download(url, dst, what=None):
                asked.append((url, Path(dst).name))
                Path(dst).write_bytes(b"x")
                setup.mark(Path(dst))

            a = types.SimpleNamespace(models_dir=str(models), gguf_dir=None)
            with mock.patch.object(setup, "download", fake_download):
                setup.fetch_gguf_shards(a, "qwen", fam, "IQ2_XS", shards, folder)
                self.assertEqual([n for _u, n in asked], [shards[0].name])             # shard 1 downloaded; shard 2 linked from the IQ3_S folder
                self.assertTrue(shards[1].exists() and setup.done(shards[1]))
                asked.clear()
                setup.fetch_gguf_shards(a, "qwen", fam, "IQ2_XS", shards, folder)
                self.assertEqual(asked, [])                                             # everything is there: nothing downloads
        self.assertTrue(asked == [] and shards[0].name.endswith("-00001-of-00002.gguf"))

    def test_the_url_is_the_pinned_one(self):
        fam = setup.FAMILIES["coder"]
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            folder = t / "models" / "coder-iq1_m"
            folder.mkdir(parents=True)
            shards = [folder / setup.model_file(fam, "IQ1_M", i) for i in range(1, setup.model_shards(fam, "IQ1_M") + 1)]
            urls = []
            a = types.SimpleNamespace(models_dir=str(t / "models"), gguf_dir=None)
            with mock.patch.object(setup, "download", lambda url, dst, what=None: (urls.append(url), Path(dst).write_bytes(b"x"), setup.mark(Path(dst)))):
                setup.fetch_gguf_shards(a, "coder", fam, "IQ1_M", shards, folder)
        self.assertEqual(urls, [setup.model_hf(fam, "IQ1_M") + s.name for s in shards])


class ArcInstall(unittest.TestCase):
    def args(self, **kw):
        base = dict(family="qwen", model="IQ2_XS", gguf_dir=None, models_dir=None, data_dir=None, context=32768, kv="int8", port=None, host=None,
                    api_key=None, browser=None, check=False, yes=True, move_data=False, set_default_data_dir=False, prepare_pack=None)
        base.update(kw)
        return mock.Mock(**base)

    def run_setup(self, a, data, home, *, windows=True, free=500.0, ram=64.0):
        self.fetched, self.packed, self.said = [], None, []

        def fake_fetch(args, family, fam, model, shards, models_dir):
            self.fetched.append((model, [s.name for s in shards]))
            for s in shards:
                s.parent.mkdir(parents=True, exist_ok=True)
                s.write_bytes(b"x")

        def fake_pack(args):
            pack = Path(args.prepare_pack)
            (pack / "tokenizer").mkdir(parents=True, exist_ok=True)
            (pack / "tokenizer" / "vocab.json").write_text("{}")
            (pack / "index.txt").write_text("x")
            self.packed = args.prepare_pack
            return 0

        def fake_fail(message, hint=None, **kw):
            self.said.append(message)
            raise SystemExit(1)

        patches = [mock.patch.object(setup, "CONTROL", True), mock.patch.object(setup, "_CONTROL_HOME", home), mock.patch.object(setup, "data_folder_for", lambda a: (data, [])),
                   mock.patch.object(setup, "prepare_pack_only", fake_pack), mock.patch.object(setup, "fetch_gguf_shards", fake_fetch), mock.patch.object(setup, "check_shards", lambda shards: None), mock.patch.object(setup, "fail", fake_fail),
                   mock.patch.object(setup, "free_gb", lambda p: free), mock.patch.object(setup, "ram_gb", lambda: ram),
                   mock.patch.object(setup, "warn", lambda m, *a, **k: self.said.append("WARN " + m)),
                   mock.patch.object(intel_app, "arc_cards", lambda root="", platform=None: [dict(A750)]),
                   mock.patch("strata_cli.launch.adopt.intel_driver", lambda: "xe"), mock.patch.object(intel_app, "supported_here", lambda platform=None: True)]
        host = WIN if windows else LINUX                 # the PC the test describes, not the one it runs on (Windows only runs the gated Intel packs: intel_app.route_here)
        patches += [mock.patch.object(intel_app, "sys", host), mock.patch("strata_cli.launch.adopt.sys", host)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return setup.intel_control_setup(a)

    def test_a_gated_pack_without_its_files_downloads_prepares_and_writes_the_settings(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            data, home = t / "Strata-data", t / "install"
            data.mkdir()
            home.mkdir()
            self.assertEqual(self.run_setup(self.args(), data, home), 0)
            self.assertEqual([m for m, _n in self.fetched], ["IQ2_XS"])
            self.assertEqual(self.packed, str(data / "packs" / "iq2_xs"))
            cfg = json.loads((home / "strata-iq2_xs.json").read_text(encoding="utf-8"))
        a = cfg["args"]
        self.assertEqual((cfg["backend"], a[a.index("--spec") + 1]), ("sycl", "2"))
        self.assertNotIn("--suffix-draft", a)                                    # IQ2_XS on Windows: fast mode by default (owner, 2026-12-03): the drafting rule adds DFlash2 at Load, nothing forces plain

    def test_a_pack_that_is_not_gated_on_windows_keeps_the_block_with_its_words(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            data, home = t / "Strata-data", t / "install"
            data.mkdir()
            home.mkdir()
            with self.assertRaises(SystemExit):
                self.run_setup(self.args(model="Q2_0"), data, home)
            self.assertEqual(self.fetched, [])
            self.assertTrue(any("no Intel Arc engine" in m for m in self.said), self.said)                # the route check says it first, with the sizes that run on a Windows Arc in its hint

    def test_linux_downloads_every_size(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            data, home = t / "Strata-data", t / "install"
            data.mkdir()
            home.mkdir()
            self.assertEqual(self.run_setup(self.args(model="Q2_0"), data, home, windows=False), 0)
            self.assertEqual([m for m, _n in self.fetched], ["Q2_0"])

    def test_the_disk_is_checked_before_anything_downloads_and_the_ram_is_said(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            data, home = t / "Strata-data", t / "install"
            data.mkdir()
            home.mkdir()
            with self.assertRaises(SystemExit):
                self.run_setup(self.args(), data, home, free=20.0)                       # 68 GB to fetch, 20 GB free
            self.assertEqual(self.fetched, [])
            self.assertTrue(any("not enough free disk space" in m for m in self.said), self.said)
            self.run_setup(self.args(), data, home, ram=16.0)
            self.assertTrue(any(m.startswith("WARN") and "16 GB of RAM" in m for m in self.said), self.said)

    def test_the_fast_drafter_ram_note(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            data, home = t / "Strata-data", t / "install"
            data.mkdir()
            home.mkdir()
            self.run_setup(self.args(model="IQ3_S"), data, home, ram=16.0)
            self.assertTrue(any(m.startswith("WARN") and "32 GB" in m and "DFlash2" in m for m in self.said), self.said)
            self.run_setup(self.args(model="IQ3_S"), data, home, ram=64.0)
            self.assertFalse(any("DFlash2" in m for m in self.said), self.said)
            self.run_setup(self.args(model="IQ2_XS", family="qwen"), data, home, ram=64.0)
            self.assertFalse(any("32 GB" in m for m in self.said), self.said)

    def test_files_that_are_there_download_nothing(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            data, home = t / "Strata-data", t / "install"
            fam = setup.FAMILIES["qwen"]
            folder = data / "models" / "IQ2_XS"
            folder.mkdir(parents=True)
            for i in range(1, setup.model_shards(fam, "IQ2_XS") + 1):
                (folder / setup.model_file(fam, "IQ2_XS", i)).write_bytes(b"x")
            home.mkdir()
            self.assertEqual(self.run_setup(self.args(), data, home), 0)
            self.assertEqual(self.fetched, [])


class Terminal(unittest.TestCase):
    """The Terminal's launcher: the installer (setup --backend sycl) for a download, the prepared-files path when the files are there."""

    def runner(self, **kw):
        from strata_cli.launch import runner as R
        from strata_cli.launch import settings as S
        r = object.__new__(R.Runner)
        r.s = S.LaunchSettings(**kw)
        return R, r

    def test_the_windows_routes_and_the_download_decision(self):
        with tempfile.TemporaryDirectory() as t:
            R, r = self.runner(family="qwen", model="IQ2_XS", data_dir=t)
            cat = mock.Mock()
            cat.tables.return_value = ({}, {"qwen": setup.FAMILIES["qwen"]}, None, None)
            cat.data_dir.return_value = Path(t)
            with mock.patch.object(R, "WINDOWS", True), mock.patch.object(intel_app, "sys", WIN), mock.patch.object(R.Runner, "catalog", new_callable=mock.PropertyMock, return_value=cat):
                self.assertTrue(r.intel_route_here())
                self.assertTrue(r.intel_downloads())                                        # gated pack, files missing
                folder = Path(t) / "models" / (setup.FAMILIES["qwen"].get("tag", "") + "IQ2_XS")
                folder.mkdir(parents=True)
                for i in range(1, setup.model_shards(setup.FAMILIES["qwen"], "IQ2_XS") + 1):
                    (folder / setup.model_file(setup.FAMILIES["qwen"], "IQ2_XS", i)).write_bytes(b"x")
                self.assertFalse(r.intel_downloads())                                       # files there: the prepared-files path
                r.s.model = "Q2_0"
                self.assertFalse(r.intel_route_here() or r.intel_downloads())               # not gated on a Windows Arc


if __name__ == "__main__":
    unittest.main()
