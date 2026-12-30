"""setup.py for NemoChonk-Nano-95B-A7B: the family table (the two packs offered, the community files known), the menu gate, the run config the installer writes for a community GGUF and for
our packs on 8 GB / 24 GB / 96 GB machines (strata_control/nemochonk_fit.py), and `choices_from_config` reading them back.  PR #10138's tests of the same names pass here too."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import tempfile
import unittest
from sparse_sized import sparse_sized
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import setup as strata_setup
from serve import nemochonk_kind, server
from strata_control import nemochonk_family as F
from strata_control import shape_engine


@contextlib.contextmanager
def unreleased_sources():
    """The shipped sources file says released:true in 0.2.35; the tests about the unreleased state (no source, no menu entry) use a file that says false."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "nemochonk-sources-unreleased.json"
        p.write_text(json.dumps({"released": False, "sources": []}), encoding="utf-8")
        with mock.patch.object(F, "SOURCES_FILE", p):
            yield


def ns(**kw):
    base = dict(yes=True, build=False, model=None, gguf_dir=None, models_dir=None, backend=None, context=None, vision=None, kv=None, tier=None, mtp=None, effort=None, parallel=None,
                rope_scaling=None, rope_scale=None, resident_budget_gib=None, low_ram=None, vram_budget_gib=None, cpu_coexec=None, host=None, api_key=None, browser=None, gpu=None, gpus=None,
                custom_label=None, data_dir=None, port=None, family=None)
    base.update(kw)
    return argparse.Namespace(**base)


class Table(unittest.TestCase):
    def test_the_two_builds_are_offered_and_the_community_files_are_known(self):
        fam = strata_setup.NEMOCHONK_FAMILIES[F.FAMILY]
        self.assertEqual(list(fam["models"]), list(F.offered_builds()))
        sizes = strata_setup.sizes_of_family(fam)
        for name in ("GSQ-RCO-IQ3_S", "GSQ-RCO-IQ2_XXS", "Ultra", "Compact", "BF16-MXFP4", "Q4_K_M"):
            self.assertIn(name, sizes)
        self.assertTrue(fam["nemochonk"])
        self.assertEqual(fam["tag"], F.TAG)

    def test_the_family_is_in_every_table_setup_merges(self):
        self.assertIn(F.FAMILY, strata_setup.NEMOCHONK_FAMILIES)
        for text in ("**LING32_FAMILIES, **NEMOCHONK_FAMILIES, **QWEN4_FAMILIES",):
            self.assertIn(text, (ROOT / "setup.py").read_text(encoding="utf-8"))

    def test_the_menu_gate_follows_the_release_switch(self):
        with unreleased_sources(), mock.patch.dict("os.environ", {}, clear=False) as env:
            env.pop(F.SHOW_ENV, None)
            env.pop(F.SOURCE_ENV, None)
            self.assertFalse(strata_setup.nemochonk_offered(ns(gguf_dir=None, models_dir=tempfile.gettempdir() + "/nowhere-nc")))
            env[F.SHOW_ENV] = "1"
            self.assertTrue(strata_setup.nemochonk_offered(ns()))
            self.assertTrue(strata_setup.nemochonk_offered(ns(), hip=True, gpu={"name": "x"}))      # PR #10138's keyword arguments are accepted

    def test_cards_for_the_plan(self):
        cards, unified, mac = strata_setup.nemochonk_cards({"index": 0, "name": "x", "vram_gb": 24.0}, [])
        self.assertEqual((len(cards), unified, mac), (1, False, False))
        self.assertEqual(strata_setup.nemochonk_cards({"unified_gb": 64.0, "uma": True}, [])[1:], (True, True))
        self.assertEqual(strata_setup.nemochonk_cards({"uma": True, "vram_gb": 64.0}, [])[1:], (True, False))
        # #10329: integer GPU indices in `multi` resolve to card dicts (via gpu_info on CUDA or amd list on HIP)
        g0 = {"index": 0, "name": "RTX 3060", "vram_gb": 12.0, "arch": "86"}
        g1 = {"index": 1, "name": "RTX 3060", "vram_gb": 12.0, "arch": "86"}
        with mock.patch.object(strata_setup, "gpu_info", side_effect=lambda i: g0 if i == 0 else g1):
            cards2, u2, m2 = strata_setup.nemochonk_cards(g0, [0, 1])
        self.assertEqual((len(cards2), u2, m2), (2, False, False))
        self.assertEqual([c["index"] for c in cards2], [0, 1])
        # HIP resolves from amd list
        a0 = {"index": 0, "name": "RX 7900 XTX", "vram_gb": 24.0, "arch": "gfx1100"}
        a1 = {"index": 1, "name": "RX 7900 XTX", "vram_gb": 24.0, "arch": "gfx1100"}
        cards_hip, _, _ = strata_setup.nemochonk_cards(a0, [0, 1], hip=True, amd=[a0, a1])
        self.assertEqual([c["index"] for c in cards_hip], [0, 1])

    def test_pack_pins_only_explicit_kv_formats(self):
        for word in ("q8_0", "q4_0", "bf16", "int8", None):
            plan = strata_setup.nemochonk_plan(ns(kv=word, parallel=4), "Ultra", [{"index": 0, "vram_gb": 32}],
                                               128, False, False, 131072, False)
            args = plan["args"]
            if word in ("int8", None):
                self.assertNotIn("--kv", args)
            else:
                self.assertEqual(args[args.index("--kv") + 1], word)


class ChoicesFromConfig(unittest.TestCase):
    def read(self, name: str, cfg: dict) -> dict:
        with tempfile.TemporaryDirectory(prefix="strata-nemo-cfg-") as td:
            p = Path(td) / name
            p.write_text(json.dumps(cfg), encoding="utf-8")
            return strata_setup.choices_from_config(p)

    def test_a_pack_config(self):
        pack = "C:/m/" + F.MODEL_FILES["Compact"]
        ch = self.read("strata-nemochonk-compact.json", {"arch": "nemochonk", "args": ["--model", pack, "--ctx", "65536", "--mtp", "1", "--mtp-dir", "C:/m/" + F.DMTP5_FILE],
                                                            F.DMTP5_CONFIG_KEY: "C:/m/" + F.DMTP5_FILE, F.VISION_CONFIG_KEY: "C:/m/v", "port": 8080})
        self.assertEqual((ch["family"], ch["model"], ch["context"], ch["mtp"], ch["vision"]), (F.FAMILY, "Compact", 65536, "on", "yes"))
        off = self.read("strata-nemochonk-ultra.json", {"arch": "nemochonk", "args": ["--model", "C:/m/x", "--ctx", "8192"], "port": 8080})
        self.assertEqual((off["model"], off["mtp"], off["vision"]), ("Ultra", "off", "none"))

    def test_a_community_gguf_config(self):
        ch = self.read("strata-nemochonk-q4_k_m.json", {"arch": "nemochonk", "args": ["--model", "/models/NemoChonk-Q4_K_M.gguf", "--ctx", "16384"], "port": 8080})
        self.assertEqual((ch["family"], ch["model"], ch["context"]), (F.FAMILY, "Q4_K_M", 16384))


class Install(unittest.TestCase):
    """install_nemochonk with the engine and the network stubbed: what it writes."""

    def run_install(self, a, gpu, ram, home_dir, cuda=13, multi=None, hip=False, amd=None):
        engine_dir = home_dir / "engine-nemochonk"
        engine_dir.mkdir(exist_ok=True)
        exe = engine_dir / shape_engine.exe_name(shape_engine.NEMOCHONK_SHAPE)
        exe.write_bytes(b"stub")
        with mock.patch.object(strata_setup, "nemochonk_backend", return_value="hip" if hip else "cuda"), \
                mock.patch.object(F, "platform_key", return_value="linux-x86_64"), \
                mock.patch.object(strata_setup, "home", return_value=home_dir), \
                mock.patch.object(strata_setup, "pip_install"), \
                mock.patch.object(strata_setup, "engine_step", return_value=(None, engine_dir, {"version": "1", "component": "strata-nemochonk"}, [], gpu, "none")), \
                mock.patch.object(strata_setup, "engine_exe", return_value=str(exe)), \
                mock.patch.object(strata_setup, "data_folder_for", return_value=(home_dir / "data", False)), \
                mock.patch.object(strata_setup, "free_gb", return_value=900.0), \
                mock.patch.object(strata_setup, "hy4_pc", return_value=(gpu.get("vram_gb"), ram, False)), \
                mock.patch("builtins.input", side_effect=AssertionError("input() must not be called with --yes")):
            return strata_setup.install_nemochonk(a, F.FAMILY, gpu, hip, amd or [], cuda, multi if multi is not None else [], 8080, ram, None)

    def run_hip_install(self, a, gpu, amd, multi, home_dir, roles=None, roles_cards=None):
        """One stubbed HIP install with a complete local pack; return the config it writes."""
        folder = home_dir / "models" / F.FAMILY
        (folder / "tokenizer").mkdir(parents=True)
        for n in (F.MODEL_FILES["Ultra"], F.VISION_FILE, F.DMTP5_FILE):
            with open(folder / n, "wb") as f:
                sparse_sized(f, F.FILES[n][0])
        for n in F.TOKENIZER_NEEDED:
            (folder / "tokenizer" / n).write_text("{}", encoding="utf-8")
        gpu = {**gpu, "count": len(amd)}
        a.models_dir = str(home_dir / "models")
        a.model = "Ultra"
        a.context = 65536
        a.gpu = gpu["index"]
        a._roles = roles
        if roles_cards is not None:
            a._roles_cards = roles_cards
        with mock.patch.object(strata_setup, "verify_sha256"), mock.patch.object(strata_setup, "done", return_value=True):
            self.assertEqual(self.run_install(a, gpu, 64.0, home_dir, hip=True, amd=amd, multi=multi), 0)
        return json.loads((home_dir / "strata-nemochonk-ultra.json").read_text(encoding="utf-8"))

    def assert_hip_start(self, cfg, visible, peer):
        """The installer and serve agree on the flags and on the physical devices exposed to HIP."""
        args = cfg["args"]
        self.assertEqual("--peer-device" in args, peer)
        self.assertEqual("--peer-pool" in args, peer)
        if peer:
            self.assertEqual(args[args.index("--peer-device") + 1], "1")
        # Exercise the serve-time fallback too: an older/saved config has no peer flags in args.
        saved_args = list(args)
        if "--peer-device" in saved_args:
            i = saved_args.index("--peer-device")
            del saved_args[i:i + 2]
        saved_args = [x for x in saved_args if x != "--peer-pool"]
        with mock.patch.object(nemochonk_kind, "memory_args", side_effect=lambda x, *a, **kw: x):
            served = nemochonk_kind.engine_args({**cfg, "args": saved_args}, "strata-nemochonk", announce=False)
        self.assertEqual("--peer-device" in served, peer)
        self.assertEqual("--peer-pool" in served, peer)
        if peer:
            self.assertEqual(served[served.index("--peer-device") + 1], "1")
        with mock.patch.dict(server.os.environ, {}, clear=True):
            env = server.child_env(cfg)
        self.assertEqual(env.get("HIP_VISIBLE_DEVICES"), visible)

    def test_a_community_gguf_is_refused_early(self):
        nv = {"index": 0, "name": "RTX 3090", "vram_gb": 24.0, "arch": "86"}
        with tempfile.TemporaryDirectory(prefix="strata-nemo-inst-") as td:
            home_dir = Path(td)
            gguf = home_dir / "NemoChonk-Nano-95B-Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")
            a = ns(gguf_dir=str(gguf), models_dir=str(home_dir / "models"))
            with mock.patch.object(strata_setup, "fail", side_effect=SystemExit(1)) as m_fail:
                with self.assertRaises(SystemExit):
                    self.run_install(a, nv, 64.0, home_dir)
            self.assertTrue(m_fail.called)
            self.assertIn(".strata", m_fail.call_args[0][0])
            self.assertFalse((home_dir / "strata-nemochonk-q4_k_m.json").exists())

    def test_nothing_to_install_without_a_source_stops_plainly(self):
        nv = {"index": 0, "name": "RTX 3090", "vram_gb": 24.0, "arch": "86"}
        with tempfile.TemporaryDirectory(prefix="strata-nemo-inst-") as td:
            home_dir = Path(td)
            a = ns(models_dir=str(home_dir / "models"), model="Compact", context=32768)
            with unreleased_sources(), mock.patch.dict("os.environ", {}, clear=False) as env:
                env.pop(F.SOURCE_ENV, None)
                with self.assertRaises(SystemExit):
                    self.run_install(a, nv, 64.0, home_dir)

    def test_our_pack_files_in_the_folder_are_used_and_the_config_follows_the_plan(self):
        for vram, ram, tier in ((8.0, 32.0, "C"), (24.0, 64.0, "B"), (96.0, 128.0, "A")):
            nv = {"index": 0, "name": f"{vram:g} GB card", "vram_gb": vram, "arch": "86"}
            with tempfile.TemporaryDirectory(prefix="strata-nemo-inst-") as td:
                home_dir = Path(td)
                folder = home_dir / "models" / F.FAMILY
                (folder / "tokenizer").mkdir(parents=True)
                with open(folder / F.MODEL_FILES["Compact"], "wb") as f:
                    sparse_sized(f, F.FILES[F.MODEL_FILES["Compact"]][0])
                for n in (F.DMTP5_FILE, F.VISION_FILE):
                    with open(folder / n, "wb") as f:
                        sparse_sized(f, F.FILES[n][0])
                for n in F.TOKENIZER_NEEDED:
                    (folder / "tokenizer" / n).write_text("{}", encoding="utf-8")
                a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536)
                with mock.patch.object(strata_setup, "verify_sha256"), mock.patch.object(strata_setup, "done", return_value=True), \
                        mock.patch.object(strata_setup, "nemochonk_ram_available_gib", return_value=None):
                    self.assertEqual(self.run_install(a, nv, ram, home_dir), 0, (vram, ram))
                cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
                args = cfg["args"]
                self.assertEqual(args[args.index("--ctx") + 1], "65536")
                self.assertEqual(cfg["nemochonk_plan"]["tier_mode"], tier, (vram, ram))
                self.assertEqual(cfg["model_name"], "nemochonk-compact")
                want_dmtp5 = vram >= 23.0                                            # Ampere >= 24 GB drafts by default with Fast Partial-MTP; 8 GB stays off
                self.assertEqual("--dmtp5" in args, want_dmtp5, vram)
                self.assertEqual(F.DMTP5_CONFIG_KEY in cfg, want_dmtp5, vram)
                self.assertNotIn("--mtp", args)
                self.assertEqual(args[args.index("--vision") + 1], str(folder / F.VISION_FILE))        # ncx's flags: --vision PACK --vision-mode cpu|gpu
                self.assertEqual(args[args.index("--vision-mode") + 1], "gpu", vram)
                self.assertNotIn("--mmproj", args)
                self.assertEqual(cfg[F.VISION_DEVICE_KEY], "gpu", vram)                                # v0.2.47 ALL-GPU dynamic elastic Vision (0.00 GiB idle VRAM)
                self.assertEqual(cfg[F.VISION_RAM_KEY], 0.0, vram)
                self.assertEqual(cfg[F.VISION_CONFIG_KEY], str(folder / F.VISION_FILE))
                self.assertTrue(cfg["tokenizer"].endswith(F.SERVE_TOKENIZER_DIR))          # serve converts into its own folder, not into the download folder tokenizer/
                for bad in ("--tier", "--max-running", "--kv-host", "--ep", "--tokenizer", "--max-context", "--promote", "--elastic", "--gpus", "--kv"):
                    self.assertNotIn(bad, args)


    def test_drafting_is_fetched_and_written_only_when_on(self):
        big = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vram_gb": 31.4, "arch": "120"}       # BW_BIG: drafts by default
        amp24 = {"index": 0, "name": "NVIDIA GeForce RTX 3090", "vram_gb": 23.6, "arch": "86"}     # Ampere 24 GB: drafts by default (Fast Partial-MTP)
        other = {"index": 0, "name": "NVIDIA GeForce RTX 2080 Ti", "vram_gb": 11.0, "arch": "75"}  # Turing: does not draft
        for nv, mtp, want in ((big, None, True), (big, "off", False), (big, "on", True),
                              (amp24, None, True), (amp24, "off", False), (amp24, "on", True),
                              (other, None, False), (other, "off", False), (other, "on", False)):
            with tempfile.TemporaryDirectory(prefix="strata-nemo-inst-") as td:
                home_dir = Path(td)
                folder = home_dir / "models" / F.FAMILY
                (folder / "tokenizer").mkdir(parents=True)
                for n in (F.MODEL_FILES["Compact"], F.VISION_FILE) + ((F.DMTP5_FILE,) if want else ()):          # the shard is on the disk only for the opt-in run: nothing is downloaded otherwise
                    with open(folder / n, "wb") as f:
                        sparse_sized(f, F.FILES[n][0])
                for n in F.TOKENIZER_NEEDED:
                    (folder / "tokenizer" / n).write_text("{}", encoding="utf-8")
                a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, mtp=mtp)
                with mock.patch.object(strata_setup, "verify_sha256"), mock.patch.object(strata_setup, "done", return_value=True),                         mock.patch.object(strata_setup, "download", side_effect=AssertionError("the DMTP5 shard must not be downloaded unless drafting is on")):
                    self.assertEqual(self.run_install(a, nv, 64.0, home_dir), 0, mtp)
                cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
                self.assertEqual("--dmtp5" in cfg["args"], want, (nv["name"], mtp))
                self.assertNotIn("--mtp", cfg["args"])
                self.assertEqual(F.DMTP5_CONFIG_KEY in cfg, want, (nv["name"], mtp))

    def test_off_after_on_turns_drafting_off(self):
        # live-qa-winmac 12-19: the Draft layer Off after On (install op `mtp: off`) kept nemochonk_dmtp5 through carry_over, so the engine still started with the shard
        big = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vram_gb": 31.4, "arch": "120"}
        with tempfile.TemporaryDirectory(prefix="strata-nemo-inst-") as td:
            home_dir = Path(td)
            folder = home_dir / "models" / F.FAMILY
            (folder / "tokenizer").mkdir(parents=True)
            for n in (F.MODEL_FILES["Compact"], F.VISION_FILE, F.DMTP5_FILE):
                with open(folder / n, "wb") as f:
                    sparse_sized(f, F.FILES[n][0])
            for n in F.TOKENIZER_NEEDED:
                (folder / "tokenizer" / n).write_text("{}", encoding="utf-8")
            written = home_dir / "strata-nemochonk-compact.json"
            for mtp, want in ((None, True), ("off", False), (None, False), ("on", True), ("off", False)):
                a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, mtp=mtp)
                with mock.patch.object(strata_setup, "verify_sha256"), mock.patch.object(strata_setup, "done", return_value=True):
                    self.assertEqual(self.run_install(a, big, 64.0, home_dir), 0, mtp)
                cfg = json.loads(written.read_text(encoding="utf-8"))
                if mtp is None and cfg.get("mtp") is False:
                    want = False                                                   # the Off saved before stays until `--mtp on` (the app's switch reads it)
                self.assertEqual(F.DMTP5_CONFIG_KEY in cfg and cfg.get("mtp") is not False, want, mtp)
                if mtp == "off":
                    self.assertNotIn(F.DMTP5_CONFIG_KEY, cfg)
                    self.assertNotIn("--dmtp5", cfg["args"])
                    self.assertIs(cfg.get("mtp"), False)
                if mtp == "on":
                    self.assertNotIn("mtp", cfg)                                   # `--mtp on` clears the Off
                    self.assertIn(F.DMTP5_CONFIG_KEY, cfg)

    def test_a_setup_run_without_the_switch_keeps_the_drafter_off(self):
        # the Off was kept as "mtp": false, but the drafter was written beside it (the key and --dmtp5 FILE), so the engine loaded it again
        card = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vram_gb": 31.4, "arch": "120"}
        with tempfile.TemporaryDirectory(prefix="strata-nemo-inst-") as td:
            home_dir = Path(td)
            folder = home_dir / "models" / F.FAMILY
            (folder / "tokenizer").mkdir(parents=True)
            for n in (F.MODEL_FILES["Compact"], F.VISION_FILE, F.DMTP5_FILE):
                with open(folder / n, "wb") as f:
                    sparse_sized(f, F.FILES[n][0])
            for n in F.TOKENIZER_NEEDED:
                (folder / "tokenizer" / n).write_text("{}", encoding="utf-8")
            written = home_dir / "strata-nemochonk-compact.json"

            def setup_run(mtp):
                a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, mtp=mtp)
                with mock.patch.object(strata_setup, "verify_sha256"), mock.patch.object(strata_setup, "done", return_value=True):
                    self.assertEqual(self.run_install(a, card, 64.0, home_dir), 0, mtp)
                return json.loads(written.read_text(encoding="utf-8"))

            self.assertIn("--dmtp5", setup_run(None)["args"])                      # a fresh install drafts on this card
            off = setup_run("off")
            again = setup_run(None)
            self.assertNotIn("--dmtp5", again["args"])
            self.assertNotIn(F.DMTP5_CONFIG_KEY, again)
            self.assertIs(again.get("mtp"), False)
            self.assertEqual(again["args"], off["args"], "the memory plan is the one without the drafter")
            on = setup_run("on")
            self.assertIn("--dmtp5", on["args"])
            self.assertNotIn("mtp", on)
            self.assertIn("--dmtp5", setup_run(None)["args"])                      # and On stays on

    def test_which_run_config_the_saved_off_is_read_from(self):
        with tempfile.TemporaryDirectory(prefix="strata-nemo-off-") as td:
            mine, earlier = Path(td) / "strata-nemochonk-compact.json", Path(td) / "earlier" / "strata-nemochonk-compact.json"
            earlier.parent.mkdir()
            other = earlier.with_name("strata-nemochonk-ultra.json")
            for path in (earlier, other):
                path.write_text('{"mtp": false}', encoding="utf-8-sig")            # as a Windows editor saves it
            saved_off = strata_setup.nemochonk_saved_off
            self.assertFalse(saved_off(mine, None))
            self.assertTrue(saved_off(mine, earlier))
            self.assertFalse(saved_off(mine, other), "another build's config says nothing about this one")
            for text, want in (("{}", False), ('{"mtp": true}', False), ('{"mtp": null}', False), ('{"mtp": 0}', False), ("not json", False), ('{"mtp": false}', True)):
                mine.write_text(text, encoding="utf-8")
                self.assertIs(saved_off(mine, earlier), want, f"this folder's config comes first: {text}")

    def test_the_default_downloads_the_shard_on_a_big_card(self):
        nv = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vram_gb": 31.4, "arch": "120"}
        with tempfile.TemporaryDirectory(prefix="strata-nemo-inst-") as td:
            home_dir = Path(td)
            folder = home_dir / "models" / F.FAMILY
            (folder / "tokenizer").mkdir(parents=True)
            for n in (F.MODEL_FILES["Compact"], F.VISION_FILE):                  # a 0.2.35 install: the model and pictures, no DMTP5 shard
                with open(folder / n, "wb") as f:
                    sparse_sized(f, F.FILES[n][0])
            for n in F.TOKENIZER_NEEDED:
                (folder / "tokenizer" / n).write_text("{}", encoding="utf-8")
            fetched = []

            def fetch(a, name, where, own, words):
                fetched.append(name)
                p = where / name
                if not p.is_file():
                    with open(p, "wb") as f:
                        sparse_sized(f, F.FILES[name][0])
                return p
            a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536)
            with mock.patch.object(strata_setup, "verify_sha256"), mock.patch.object(strata_setup, "done", return_value=True), \
                    mock.patch.object(strata_setup, "nemochonk_fetch_optional", side_effect=fetch):
                self.assertEqual(self.run_install(a, nv, 64.0, home_dir), 0)
            self.assertIn(F.DMTP5_FILE, fetched)
            cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg[F.DMTP5_CONFIG_KEY], str(folder / F.DMTP5_FILE))

    def test_multi_gpu_writes_single_lead_when_not_peer_and_pair_when_peer(self):
        # #10329 / #10732: 2x3060 (2x12 GB) falls back to single lead GPU (no --peer-device, cfg["gpu"] == 0);
        # 2x3090 (2x24 GB) Compact uses peer mode with cfg["gpu"] keeping physical indices and --peer-device set to visible ordinal 1.
        for vram, idx1, want_peer, want_gpu in ((12.0, 1, False, 0), (24.0, 1, True, [0, 1]), (24.0, 2, True, [0, 2])):
            g0 = {"index": 0, "name": f"Card0 {vram:g}G", "vram_gb": vram, "arch": "86", "count": 2}
            g1 = {"index": idx1, "name": f"Card1 {vram:g}G", "vram_gb": vram, "arch": "86", "count": 2}
            with tempfile.TemporaryDirectory(prefix="strata-nemo-multi-") as td:
                home_dir = Path(td)
                folder = home_dir / "models" / F.FAMILY
                (folder / "tokenizer").mkdir(parents=True)
                for n in (F.MODEL_FILES["Compact"], F.VISION_FILE, F.DMTP5_FILE):
                    with open(folder / n, "wb") as f:
                        sparse_sized(f, F.FILES[n][0])
                for n in F.TOKENIZER_NEEDED:
                    (folder / "tokenizer" / n).write_text("{}", encoding="utf-8")
                a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536)
                with mock.patch.object(strata_setup, "verify_sha256"), mock.patch.object(strata_setup, "done", return_value=True), \
                        mock.patch.object(strata_setup, "gpu_info", side_effect=lambda i: g0 if i == 0 else g1):
                    self.assertEqual(self.run_install(a, g0, 64.0, home_dir, multi=[0, idx1]), 0, (vram, idx1))
                cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
                self.assertEqual("--peer-device" in cfg["args"], want_peer, (vram, idx1))
                self.assertEqual(cfg.get("gpu"), want_gpu, (vram, idx1))
                if want_peer:
                    self.assertEqual(cfg["args"][cfg["args"].index("--peer-device") + 1], "1", (vram, idx1))

    def test_hip_gpu_order_roles_and_visible_devices(self):
        cards = [
            {"index": 0, "name": "RX 6600", "vram_gb": 8.0, "arch": "gfx1032"},
            {"index": 1, "name": "RX 7900 XT", "vram_gb": 20.0, "arch": "gfx1100"},
            {"index": 2, "name": "RX 6600 XT", "vram_gb": 8.0, "arch": "gfx1032"},
            {"index": 3, "name": "RX 7900 XT", "vram_gb": 20.0, "arch": "gfx1100"},
        ]
        by_index = {c["index"]: c for c in cards}
        with tempfile.TemporaryDirectory(prefix="strata-nemo-hip-one-") as td:
            cfg = self.run_hip_install(ns(), by_index[1], [by_index[1]], [], Path(td))
            self.assertEqual(cfg.get("gpu"), 1)
            self.assert_hip_start(cfg, "1", False)

        for order in ([1, 3], [3, 1]):
            with self.subTest(order=order), tempfile.TemporaryDirectory(prefix="strata-nemo-hip-two-") as td:
                chosen = [by_index[i] for i in order]
                cfg = self.run_hip_install(ns(), chosen[0], cards, order, Path(td))
                self.assertEqual(cfg.get("gpu"), order)
                self.assert_hip_start(cfg, ",".join(str(i) for i in order), True)

        role_cases = [
            ({0: "off", 1: "helper", 2: "off", 3: "main"}, [1, 3], 3, "3,1"),
            ({0: "off", 1: "main", 2: "off", 3: "helper"}, [3, 1], 1, "1,3"),
        ]
        for roles, order, main, want_vis in role_cases:
            for cached_cards in (False, True):
                with self.subTest(roles=roles, cached_cards=cached_cards), tempfile.TemporaryDirectory(prefix="strata-nemo-hip-roles-") as td:
                    chosen = [by_index[i] for i in order]
                    cfg = self.run_hip_install(ns(), by_index[main], cards, order, Path(td), roles=roles,
                                               roles_cards=cards if cached_cards else None)
                    self.assertEqual(cfg.get("gpu"), order)
                    self.assertEqual(cfg.get("gpu_roles"), {str(i): roles[i] for i in sorted(roles)})
                    self.assertEqual(cfg.get("gpu_order"), "as_given")
                    self.assert_hip_start(cfg, want_vis, True)

    def test_live_available_ram_selects_compact_on_48gb_desktop(self):
        nv = {"index": 0, "name": "RTX 3090", "vram_gb": 24.0, "arch": "86"}
        with tempfile.TemporaryDirectory(prefix="strata-nemo-ram-") as td:
            home_dir = Path(td)
            folder = home_dir / "models" / F.FAMILY
            (folder / "tokenizer").mkdir(parents=True)
            gsq_file = F.GSQRCO_MODEL_FILES["GSQ-RCO-IQ3_S"]
            for n in (gsq_file, F.MODEL_FILES["Compact"], F.VISION_FILE, F.DMTP5_FILE):
                with open(folder / n, "wb") as f:
                    sparse_sized(f, F.ALL_FILES[n][0])
            for n in F.TOKENIZER_NEEDED:
                (folder / "tokenizer" / n).write_text("{}", encoding="utf-8")
            a = ns(models_dir=str(home_dir / "models"), model=None, context=65536)
            with mock.patch.object(strata_setup, "verify_sha256"), mock.patch.object(strata_setup, "done", return_value=True), \
                    mock.patch.object(strata_setup, "ram_gb", return_value=48.0), \
                    mock.patch.object(strata_setup, "ram_free_gb", return_value=32.0):
                self.assertEqual(self.run_install(a, nv, 48.0, home_dir), 0)
            self.assertTrue((home_dir / "strata-nemochonk-gsq-rco-iq3_s.json").is_file())
            self.assertFalse((home_dir / "strata-nemochonk-ultra.json").exists())
            # And when GSQ-RCO is gated off, live 32 GB available RAM still selects Compact over Ultra
            with mock.patch.object(strata_setup, "verify_sha256"), mock.patch.object(strata_setup, "done", return_value=True), \
                    mock.patch.object(strata_setup, "ram_gb", return_value=48.0), \
                    mock.patch.object(strata_setup, "ram_free_gb", return_value=32.0), \
                    mock.patch.object(F, "gsqrco_released", return_value=False), \
                    mock.patch.object(F, "gsqrco_shown", return_value=False):
                self.assertEqual(self.run_install(a, nv, 48.0, home_dir), 0)
            self.assertTrue((home_dir / "strata-nemochonk-compact.json").is_file())
            self.assertFalse((home_dir / "strata-nemochonk-ultra.json").exists())

    def test_p01_short_gsqrco_names_route_to_exact_build(self):
        nv = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vram_gb": 31.4, "arch": "120"}
        for short_name, want_build in (("IQ2_XS", "GSQ-RCO-IQ2_XS"), ("IQ3_XXS", "GSQ-RCO-IQ3_XXS"), ("IQ2_S", "GSQ-RCO-IQ2_S")):
            with tempfile.TemporaryDirectory(prefix="strata-nemo-short-") as td:
                home_dir = Path(td)
                folder = home_dir / "models" / F.FAMILY
                (folder / "tokenizer").mkdir(parents=True)
                fname = F.GSQRCO_MODEL_FILES[want_build]
                for n in (fname, F.VISION_FILE, F.DMTP5_FILE):
                    with open(folder / n, "wb") as f:
                        sparse_sized(f, F.ALL_FILES[n][0])
                for n in F.TOKENIZER_NEEDED:
                    (folder / "tokenizer" / n).write_text("{}", encoding="utf-8")
                a = ns(models_dir=str(home_dir / "models"), model=short_name, context=65536)
                with mock.patch.object(strata_setup, "verify_sha256"), mock.patch.object(strata_setup, "done", return_value=True):
                    self.assertEqual(self.run_install(a, nv, 64.0, home_dir), 0, short_name)
                cfg_path = home_dir / f"strata-nemochonk-{want_build.lower()}.json"
                self.assertTrue(cfg_path.is_file(), f"expected {cfg_path.name} for --model {short_name}")
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertEqual(cfg["model_name"], f"nemochonk-{want_build.lower()}")

    def test_p04_rtx5070_and_busy_desktop_4090_load_drafter_by_total_vram(self):
        busy_5070 = {"index": 0, "name": "NVIDIA GeForce RTX 5070", "vram_gb": 11.94, "free_gb": 10.5, "arch": "120"}
        busy_4090 = {"index": 0, "name": "NVIDIA GeForce RTX 4090", "vram_gb": 23.5, "free_gb": 19.0, "arch": "89"}
        for nv in (busy_5070, busy_4090):
            with tempfile.TemporaryDirectory(prefix="strata-nemo-p04-") as td:
                home_dir = Path(td)
                folder = home_dir / "models" / F.FAMILY
                (folder / "tokenizer").mkdir(parents=True)
                fname = F.GSQRCO_MODEL_FILES["GSQ-RCO-IQ2_S"]
                for n in (fname, F.VISION_FILE, F.DMTP5_FILE):
                    with open(folder / n, "wb") as f:
                        sparse_sized(f, F.ALL_FILES[n][0])
                for n in F.TOKENIZER_NEEDED:
                    (folder / "tokenizer" / n).write_text("{}", encoding="utf-8")
                a = ns(models_dir=str(home_dir / "models"), model="GSQ-RCO-IQ2_S", context=65536)
                with mock.patch.object(strata_setup, "verify_sha256"), mock.patch.object(strata_setup, "done", return_value=True):
                    self.assertEqual(self.run_install(a, nv, 64.0, home_dir), 0, nv["name"])
                cfg = json.loads((home_dir / "strata-nemochonk-gsq-rco-iq2_s.json").read_text(encoding="utf-8"))
                self.assertIn("--dmtp5", cfg["args"], nv["name"])
                self.assertEqual(cfg[F.DMTP5_CONFIG_KEY], str(folder / F.DMTP5_FILE), nv["name"])


class OwnPackFolder(unittest.TestCase):
    """Live 0.2.35 (live-qa-lin B3): a pack in the person's own folder (--model-path / --gguf-dir) had no tokenizer and no Vision shard: the engine stopped ("the model's tokenizer is missing").
    Setup now fetches what the folder lacks into Strata's own folder (<models>/nemochonk), pinned; the person's files are used where they are and never downloaded again."""

    def run_own(self, beside=(), vram=8.0, name=None, arch="86", parallel=None):
        nv = {"index": 0, "name": name or f"{vram:g} GB card", "vram_gb": vram, "arch": arch}
        td = tempfile.TemporaryDirectory(prefix="strata-nemo-own-")
        self.addCleanup(td.cleanup)
        home_dir = Path(td.name)
        own = home_dir / "predl"
        own.mkdir()
        with open(own / F.MODEL_FILES["Compact"], "wb") as f:
            sparse_sized(f, F.FILES[F.MODEL_FILES["Compact"]][0])
        for n in beside:
            if n == F.TOKENIZER_DIR:
                (own / F.TOKENIZER_DIR).mkdir()
                for t in F.TOKENIZER_NEEDED:
                    (own / F.TOKENIZER_DIR / t).write_text("{}", encoding="utf-8")
            else:
                with open(own / n, "wb") as f:
                    sparse_sized(f, F.FILES[n][0])
        store = home_dir / "models" / F.FAMILY
        fetched = []

        def fetch(a, name, folder, own_flag):
            fetched.append((name, Path(folder), own_flag))
            dst = Path(folder) / (f"{F.TOKENIZER_DIR}/{name}" if name in F.TOKENIZER_FILES else name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if name in F.TOKENIZER_FILES:
                dst.write_text("{}", encoding="utf-8")
            else:
                with open(dst, "wb") as f:
                    sparse_sized(f, F.FILES[name][0])
            return dst
        a = ns(models_dir=str(home_dir / "models"), gguf_dir=str(own), model="Compact", context=65536, parallel=parallel)
        with mock.patch.object(strata_setup, "verify_sha256"), mock.patch.object(strata_setup, "done", return_value=True), \
                mock.patch.object(strata_setup, "nemochonk_fetch", side_effect=fetch), mock.patch.object(strata_setup, "own_strata_check"):
            self.assertEqual(Install.run_install(self, a, nv, 64.0, home_dir), 0)
        cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
        return cfg, own, store, fetched

    def test_four_slots_are_saved_without_downloading_the_drafter(self):
        cfg, _, _, fetched = self.run_own(vram=32, name="NVIDIA GeForce RTX 5090", arch="120", parallel=4)
        self.assertEqual(cfg["parallel"], 4)
        self.assertNotIn(F.DMTP5_FILE, [name for name, _, _ in fetched])
        self.assertNotIn(F.DMTP5_CONFIG_KEY, cfg)
        self.assertNotIn("--dmtp5", cfg["args"])

    def test_the_tokenizer_and_vision_come_to_stratas_folder(self):
        cfg, own, store, fetched = self.run_own()
        names = [n for n, _f, _o in fetched]
        self.assertNotIn(F.MODEL_FILES["Compact"], names)                         # the person's pack is used where it is
        for t in F.TOKENIZER_NEEDED:
            self.assertIn((t, store, False), fetched)                             # checked against the pin (own=False), into Strata's folder
        self.assertIn((F.VISION_FILE, store, False), fetched)
        self.assertEqual(cfg["args"][cfg["args"].index("--model") + 1], str(own / F.MODEL_FILES["Compact"]))
        self.assertEqual(Path(cfg["tokenizer"]), store / F.SERVE_TOKENIZER_DIR)     # serve converts store/tokenizer into store/tokenizer-serve
        self.assertEqual(cfg[F.VISION_CONFIG_KEY], str(store / F.VISION_FILE))
        self.assertEqual(cfg["args"][cfg["args"].index("--vision") + 1], str(store / F.VISION_FILE))

    def test_files_beside_the_pack_are_used_and_nothing_is_fetched(self):
        cfg, own, store, fetched = self.run_own(beside=(F.TOKENIZER_DIR, F.VISION_FILE))
        self.assertEqual(fetched, [])
        self.assertEqual(Path(cfg["tokenizer"]), own / F.SERVE_TOKENIZER_DIR)
        self.assertEqual(cfg[F.VISION_CONFIG_KEY], str(own / F.VISION_FILE))

    def test_a_planned_drafter_is_fetched_too_and_one_beside_is_used(self):
        cfg, own, store, fetched = self.run_own(vram=31.4, name="NVIDIA GeForce RTX 5090", arch="120", beside=(F.TOKENIZER_DIR,))
        self.assertIn((F.DMTP5_FILE, store, False), fetched)                      # drafting on by default on an RTX 5090 (BW_BIG): planned, so fetched
        self.assertEqual(cfg[F.DMTP5_CONFIG_KEY], str(store / F.DMTP5_FILE))
        cfg2, own2, _s2, fetched2 = self.run_own(vram=31.4, name="NVIDIA GeForce RTX 5090", arch="120", beside=(F.TOKENIZER_DIR, F.VISION_FILE, F.DMTP5_FILE))
        self.assertEqual(fetched2, [])
        self.assertEqual(cfg2[F.DMTP5_CONFIG_KEY], str(own2 / F.DMTP5_FILE))


if __name__ == "__main__":
    unittest.main()
