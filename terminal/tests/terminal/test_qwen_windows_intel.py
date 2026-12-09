"""Qwen3.8-Flash-Next on a Windows Intel Arc card (prepared for 0.2.25 while QFN-B70's gate runs; the switch intel_app.QWEN_SYCL_WINDOWS_SHIPPED stays False until it passes).

What these tests pin (QFN-B70's tested flags, literally):
  * the run config on Windows: --prefill 4096, --kv int8, --vram-reserve-mib 1024 (2048 above 32K), --stream-experts, --expert-cache auto and --spec 2 written explicitly (the sysfs rule cannot fire there), no
    --spec-min-p, no --mtp; the Coder pack gets expert-profile-coder.bin, every other pack expert-profile-sycl.bin;
  * Linux keeps its flags (--prefill auto, --spec 4, --spec-min-p 0.5);
  * the Windows route is offered for the gated packs only (QWEN_SYCL_WINDOWS_PACKS: IQ1_M with --spec 2 and the suffix drafter, IQ2_XS and IQ3_S with --spec 2 --suffix-draft 0 = plain decode), and only when the switch is on.
Offline: nothing runs but Python."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
from strata_cli.launch import adopt  # noqa: E402
from strata_control import intel_app  # noqa: E402


class Tree:
    def __init__(self, root: Path, family: str, pack_name: str):
        self.root, self.family = root, family
        self.data = root / "Strata-data"
        self.pack = self.data / "packs" / pack_name
        (self.pack / "tokenizer").mkdir(parents=True)
        (self.pack / "tokenizer" / "vocab.json").write_text("{}")
        (self.pack / "index.txt").write_text("x")
        self.models = root / "models"
        self.models.mkdir()
        self.src = root / "control"
        (self.src / "data").mkdir(parents=True)
        for name in ("expert-profile.bin", "expert-profile-coder.bin", "expert-profile-sycl.bin"):
            (self.src / "data" / name).write_bytes(b"STRP")
        for i in (1, 2):
            (self.models / f"Qwen3.8-Flash-Next-GSQ-RCO-{pack_name.split('-')[-1].upper()}-0000{i}-of-00002.gguf").write_bytes(b"x")

    def plan(self, model: str, platform: str, context: int = 32768, vram_gb: float = 32.0, drafting=None):
        fam = setup.FAMILIES[self.family]
        return adopt.plan(family=self.family, model=model, model_dir=self.models, data_dir=self.data, src=self.src, context=context, kv="int8",
                          model_name=f"{fam.get('name', self.family)}-{model.lower()}", family_def=fam, log=self.root / "x.log", backend="sycl",
                          pack_name=self.pack.name, vram_gb=vram_gb, platform=platform, drafting=drafting)


def value(args, flag):
    return args[args.index(flag) + 1]


class WindowsFlags(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        p = mock.patch("strata_cli.launch.adopt.intel_driver", lambda: "")        # Windows: no kernel driver to read, so the xe route (--stream-experts)
        p.start()
        self.addCleanup(p.stop)

    def test_coder_iq1_m_gets_the_tested_flags_and_its_own_profile(self):
        t = Tree(self.root, "coder", "coder-iq1_m")
        (t.data / "mtp" / "rt").mkdir(parents=True)                                # a draft layer on the PC is not passed on Windows Intel
        cfg, problems = t.plan("IQ1_M", "win32")
        self.assertEqual(problems, [])
        a = cfg["args"]
        self.assertEqual(value(a, "--expert-profile"), str(t.src / "data" / "expert-profile-coder.bin"))
        self.assertEqual((value(a, "--prefill"), value(a, "--spec"), value(a, "--kv"), value(a, "--vram-reserve-mib"), value(a, "--expert-cache")), ("4096", "2", "int8", "1024", "auto"))
        self.assertIn("--stream-experts", a)
        self.assertNotIn("--spec-min-p", a)
        self.assertNotIn("--suffix-draft", a)                                        # Coder IQ1_M keeps the suffix drafter (the engine's default)
        self.assertNotIn("--mtp", a)
        self.assertEqual(cfg["backend"], "sycl")

    def test_the_reserve_is_2048_above_32k_and_other_packs_use_the_sycl_profile(self):
        t = Tree(self.root, "qwen", "iq2_xs")
        cfg, problems = t.plan("IQ2_XS", "win32", context=65536)
        self.assertEqual(problems, [])
        a = cfg["args"]
        self.assertEqual(value(a, "--vram-reserve-mib"), "2048")
        self.assertEqual(value(a, "--expert-profile"), str(t.src / "data" / "expert-profile-sycl.bin"))
        self.assertEqual((value(a, "--spec"), value(a, "--prefill")), ("2", "4096"))
        self.assertNotIn("--suffix-draft", a)                                        # IQ2_XS: fast mode by default (DFlash2 at Load, owner 2026-12-03); plain decode is the Off choice or the constant
        cfg2, _p = t.plan("IQ2_XS", "win32", context=65536, drafting="off")
        self.assertEqual(value(cfg2["args"], "--suffix-draft"), "0")                 # Off: the plain decode (a 2-token window, no draft proposed)
        from strata_control import drafting
        with mock.patch.object(drafting, "INTEL_PLAIN_BY_DEFAULT", True):
            cfg3, _p = t.plan("IQ2_XS", "win32", context=65536)
        self.assertEqual(value(cfg3["args"], "--suffix-draft"), "0")                 # the constant: plain by default again
        self.assertNotIn("--spec-min-p", a)

    def test_linux_keeps_its_flags(self):
        t = Tree(self.root, "coder", "coder-iq1_m")
        cfg, problems = t.plan("IQ1_M", "linux")
        self.assertEqual(problems, [])
        a = cfg["args"]
        self.assertEqual((value(a, "--prefill"), value(a, "--spec"), value(a, "--spec-min-p")), ("auto", "4", "0.5"))
        self.assertEqual(value(a, "--expert-profile"), str(t.src / "data" / "expert-profile-coder.bin"))


class WindowsRoute(unittest.TestCase):
    def test_only_the_gated_pack_is_offered_and_only_with_the_switch_on(self):
        self.assertEqual(intel_app.QWEN_SYCL_WINDOWS_PACKS, {"IQ1_M": True, "IQ2_XS": False, "IQ3_S": False})      # the pack -> the suffix drafter (off where spec 2 is not bit-equal to plain decode)
        self.assertTrue(intel_app.QWEN_SYCL_WINDOWS_SHIPPED)
        for pack in ("IQ1_M", "IQ2_XS", "IQ3_S"):
            self.assertTrue(intel_app.route_here("qwen", "win32", pack), pack)
        self.assertTrue(intel_app.route_here("qwen", "win32"))                          # no model named: the family
        for pack in ("IQ3_XXS", "Q2_0"):
            self.assertFalse(intel_app.route_here("qwen", "win32", pack), pack)
        self.assertTrue(intel_app.route_here("ling32", "win32", "IQ3_S"))              # other families ignore the pack name
        self.assertTrue(intel_app.route_here("qwen", "win32", "IQ3_S", "qwen") and intel_app.route_here("qwen", "win32", "IQ1_M", "coder"))
        for fam in ("swift", "gyro", "unsloth"):                                       # same pack names, not gated
            self.assertFalse(intel_app.route_here("qwen", "win32", "IQ3_S", fam), fam)
        with mock.patch.object(intel_app, "QWEN_SYCL_WINDOWS_SHIPPED", False):
            self.assertFalse(intel_app.route_here("qwen", "win32", "IQ1_M"))           # the one word that turns it off
        for pack in ("IQ1_M", "IQ2_XS", "IQ3_S", "IQ3_XXS", "Q2_0"):
            self.assertTrue(intel_app.route_here("qwen", "linux", pack), pack)         # Linux: every pack


class PlainDecodeOnIntel(unittest.TestCase):
    """IQ2_XS and IQ3_S on the SYCL engine on Windows: fast mode (DFlash2) by default since the owner's decision of 2026-12-03 (drafting.INTEL_PLAIN_BY_DEFAULT = False), like Linux Arc.  The plain-decode machinery stays behind
    the constant (Auto = no drafter on a platform of INTEL_PLAIN_PLATFORMS), and Off is the plain decode in the install's flags."""

    NAMES = ("qwen3.8-flash-next-iq2_xs", "qwen3.8-flash-next-iq3_s")

    def setUp(self):
        from strata_control import drafting
        p = mock.patch.object(drafting, "_host_platform", lambda: "win32")
        p.start()
        self.addCleanup(p.stop)

    def test_the_default_is_fast_mode_on_windows_intel(self):
        from strata_control import drafting
        self.assertFalse(drafting.INTEL_PLAIN_BY_DEFAULT)
        for name in self.NAMES:
            self.assertFalse(drafting.intel_plain("sycl", name), name)
            d = drafting.decide("auto", model_name=name, backend="sycl", data_dir=None, mtp_here=False)
            self.assertEqual(d.drafter, drafting.decide("auto", model_name=name, backend="sycl", data_dir=None, mtp_here=False).drafter)
            self.assertNotEqual(drafting.choice_of("auto", model_name=name, backend="sycl"), "off")      # the engine's own Auto rule: DFlash2 where it runs, else the MTP

    def test_the_constant_brings_plain_back_and_leaves_the_other_cards_alone(self):
        from strata_control import drafting
        with mock.patch.object(drafting, "INTEL_PLAIN_BY_DEFAULT", True):
            for name in self.NAMES:
                self.assertTrue(drafting.intel_plain("sycl", name), name)
                self.assertEqual(drafting.choice_of("auto", model_name=name, backend="sycl"), "off")
                d = drafting.decide("auto", model_name=name, backend="sycl", data_dir=None, mtp_here=False)
                self.assertEqual((d.drafter, d.note, d.flags), ("off", "", ()))
                for backend in ("cuda", "hip", "metal", None):
                    self.assertFalse(drafting.intel_plain(backend, name), (backend, name))
            for name in ("qwen3.8-flash-next-q2_0", "qwen3.8-flash-next-coder-iq1_m", "swift-iq3_s", None):
                self.assertFalse(drafting.intel_plain("sycl", name), name)
            with mock.patch.object(drafting, "_host_platform", lambda: "linux"):
                self.assertFalse(drafting.intel_plain("sycl", self.NAMES[0]))                  # platforms: Windows only

    def test_a_named_drafter_and_off_are_the_persons_own(self):
        from strata_control import drafting
        name = self.NAMES[0]
        self.assertEqual(drafting.choice_of("mtp", model_name=name, backend="sycl"), "mtp")
        self.assertEqual(drafting.choice_of("off", model_name=name, backend="sycl"), "off")
        self.assertEqual(drafting.choice_of("dflash2", model_name=name, backend="sycl"), "dflash2")


if __name__ == "__main__":
    unittest.main()
