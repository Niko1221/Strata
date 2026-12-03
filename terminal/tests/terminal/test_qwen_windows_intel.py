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

    def plan(self, model: str, platform: str, context: int = 32768, vram_gb: float = 32.0):
        fam = setup.FAMILIES[self.family]
        return adopt.plan(family=self.family, model=model, model_dir=self.models, data_dir=self.data, src=self.src, context=context, kv="int8",
                          model_name=f"{fam.get('name', self.family)}-{model.lower()}", family_def=fam, log=self.root / "x.log", backend="sycl",
                          pack_name=self.pack.name, vram_gb=vram_gb, platform=platform)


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
        self.assertEqual((value(a, "--spec"), value(a, "--prefill"), value(a, "--suffix-draft")), ("2", "4096", "0"))     # IQ2_XS: plain decode (a 2-token window, the suffix drafter off: spec 2 with it is not bit-equal to plain decode here)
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
    """IQ2_XS and IQ3_S on the SYCL engine on Windows: Auto drafting is NO drafter (the plain decode QFN-B70 gated), in the app's Load and in the Terminal; one constant (drafting.INTEL_PLAIN_BY_DEFAULT) turns
    DFlash2 back on, another (INTEL_PLAIN_PLATFORMS) adds Linux."""

    NAMES = ("qwen3.8-flash-next-iq2_xs", "qwen3.8-flash-next-iq3_s")

    def setUp(self):
        from strata_control import drafting
        p = mock.patch.object(drafting, "_host_platform", lambda: "win32")
        p.start()
        self.addCleanup(p.stop)

    def test_auto_means_no_drafter_for_the_two_packs_on_sycl_only(self):
        from strata_control import drafting
        for name in self.NAMES:
            self.assertTrue(drafting.intel_plain("sycl", name), name)
            self.assertEqual(drafting.choice_of("auto", model_name=name, backend="sycl"), "off")
            d = drafting.decide("auto", model_name=name, backend="sycl", data_dir=None, mtp_here=False)
            self.assertEqual((d.drafter, d.note, d.flags), ("off", "", ()))                  # no drafter, nothing to say, no --spec 6
            self.assertFalse(drafting.wants_one_request("auto", model_name=name, backend="sycl"))     # no "one request at a time"
            self.assertFalse(drafting.needs_pack("auto", model_name=name, backend="sycl", data_dir="x"))       # nothing is fetched for it
            self.assertFalse(drafting.needs_mtp("auto", model_name=name, backend="sycl", mtp_here=False))
            for backend in ("cuda", "hip", "metal", None):
                self.assertFalse(drafting.intel_plain(backend, name), (backend, name))           # NVIDIA, AMD and Apple are untouched
        for name in ("qwen3.8-flash-next-q2_0", "qwen3.8-flash-next-iq3_xxs", "qwen3.8-flash-next-coder-iq1_m", "qwen3.8-flash-next-unsloth-iq3_s", "swift-iq3_s", None):
            self.assertFalse(drafting.intel_plain("sycl", name), name)                          # the other packs and families keep their rule

    def test_linux_keeps_its_rule_until_the_owner_says_otherwise(self):
        from strata_control import drafting
        with mock.patch.object(drafting, "_host_platform", lambda: "linux"):
            for name in self.NAMES:
                self.assertFalse(drafting.intel_plain("sycl", name))
                self.assertNotEqual(drafting.choice_of("auto", model_name=name, backend="sycl"), "off")
        with mock.patch.object(drafting, "INTEL_PLAIN_PLATFORMS", ("win", "linux")), mock.patch.object(drafting, "_host_platform", lambda: "linux"):
            self.assertTrue(drafting.intel_plain("sycl", self.NAMES[0]))                        # one word adds it

    def test_a_named_drafter_and_off_are_the_persons_own(self):
        from strata_control import drafting
        name = self.NAMES[0]
        self.assertEqual(drafting.choice_of("mtp", model_name=name, backend="sycl"), "mtp")
        self.assertEqual(drafting.choice_of("off", model_name=name, backend="sycl"), "off")
        self.assertEqual(drafting.choice_of("dflash2", model_name=name, backend="sycl"), "dflash2")      # asked for by name: the person's choice (the engine may still refuse it)

    def test_one_constant_turns_dflash2_back_on(self):
        from strata_control import drafting
        with mock.patch.object(drafting, "INTEL_PLAIN_BY_DEFAULT", False):
            for name in self.NAMES:
                self.assertFalse(drafting.intel_plain("sycl", name))
                self.assertNotEqual(drafting.choice_of("auto", model_name=name, backend="sycl"), "off")      # back to the engine's own Auto rule (DFlash2 where it runs, else the MTP)


if __name__ == "__main__":
    unittest.main()
