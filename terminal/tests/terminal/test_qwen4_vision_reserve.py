"""Qwen4 .strata tier on a CUDA card that cannot hold it with the picture reader: the Control also passes `--vision-reserve-mib 0` (qwen4_fit.vision_reserve_zero_why), and nowhere else.

The reader's weights and one picture (1137 MiB on a 5070 12 GB) are kept free of experts at the start by default, which costs Balanced 21 % of its decode speed there.  With 0 the engine keeps nothing back;
at the first picture the weights go to the card if they fit, else the CPU encoder reads it.  The Control's own fit number decides (qwen4_fit.vram_need_gib with the picture reader's need included).
Full-fit cards, the Mac (Metal, unified memory), the other backends, the UD / GGUF builds, a released engine and an explicit `--vision-reserve-mib` are unchanged.

The Mac half is a STRICT no-op: the argv of every tier, with pictures on and off and a user-written `--vision-reserve-mib` in the arguments, is compared with tests/data/qwen4/mac_argv_ca1be5afc2.json, which
was made by this same function on ca1be5afc2 (the signed Mac Control) before the change.  Regenerate it only from that commit:  python -B tests/terminal/test_qwen4_vision_reserve.py --make-mac-golden
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))                       # terminal/

from serve import qwen4_kind                                     # noqa: E402
from strata_control import qwen4_family, qwen4_fit               # noqa: E402

GOLDEN = HERE.parent / "data" / "qwen4" / "mac_argv_ca1be5afc2.json"
BUILDS = ("Compact", "Balanced", "Ultra")


def mac_argvs() -> dict:
    """Every argv builder a Mac Control reaches for a .strata tier, for each tier, pictures on and off, with and without a `--vision-reserve-mib` the person wrote."""
    out = {}
    paths = {"pack": "/m/pack", "gguf": "/m/dense.gguf", "profile": "/m/profile.json"}
    with mock.patch.object(qwen4_family, "vram_reserve_args", lambda *a, **k: []), \
            mock.patch.object(qwen4_family, "engine_has", lambda feature, components=None: True), \
            mock.patch.object(qwen4_family, "card_vram_gib", lambda device=None, models=None: 12.0):
        for build in BUILDS:
            for vision in (True, False):
                for mine in ([], ["--vision-reserve-mib", "0"], ["--vision-device", "cpu"]):
                    key = f"{build}|vision={vision}|mine={' '.join(mine)}"
                    setup = qwen4_family.metal_engine_args(paths, "/m/ple.gguf", 131072, vision=vision, build=build)
                    cfg = {"model_name": qwen4_family.model_key(build), "backend": "metal", "args": list(setup) + (["--vision"] if vision and "--vision" not in setup else []) + list(mine)}
                    rec = {"setup": setup}
                    try:
                        rec["extra"] = qwen4_kind.extra_args(dict(cfg), list(cfg["args"]), announce=False)
                    except Exception as e:                       # noqa: BLE001 - recorded, so a change in what it does shows up
                        rec["extra"] = f"{type(e).__name__}"
                    try:
                        rec["serve"] = qwen4_kind.strata_engine_args(dict(cfg), announce=False)
                    except Exception as e:                       # noqa: BLE001
                        rec["serve"] = f"{type(e).__name__}"
                    out[key] = rec
    return out


def start(build, gib, *, engine_new=True, backend="cuda", mine=(), vision=True, mtp=False, ctx=131072, kv="int8", unified=False):
    """The engine argv of a start of the standalone host with the picture reader asked for (pictures_ok forced: the engine answers vision=1)."""
    setup = qwen4_family.engine_args(f"/m/Qwen4-35B-A3B-{build}.strata", ple="/m/ple.gguf", ctx=ctx, device=0, backend=backend)
    args = list(setup) + (["--vision", "/m/Qwen4-35B-A3B-Vision.strata"] if vision else []) + list(mine)
    cfg = {"model_name": qwen4_family.model_key(build), "backend": backend, "args": args}
    with mock.patch.object(qwen4_family, "engine_has", lambda feature, components=None: engine_new), \
            mock.patch.object(qwen4_family, "card_vram_gib", lambda device=None, models=None: gib), \
            mock.patch.object(qwen4_family, "card_is_unified", lambda device=None: unified), \
            mock.patch.object(qwen4_family, "vision_ready", lambda build=None, backend=None: True), \
            mock.patch.object(qwen4_kind, "engine_reads_pictures", lambda exe=None, cfg=None: True), \
            mock.patch.object(qwen4_family, "vram_reserve_args", lambda *a, **k: []):
        return qwen4_kind.strata_engine_args(cfg, announce=False)


def value(args, flag):
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


class MacIsAStrictNoOp(unittest.TestCase):
    def test_every_mac_argv_is_what_ca1be5afc2_built(self):
        want = json.loads(GOLDEN.read_text(encoding="utf-8"))
        got = json.loads(json.dumps(mac_argvs()))
        self.assertEqual(sorted(got), sorted(want))
        for key in want:
            self.assertEqual(got[key], want[key], key)

    def test_a_mac_start_never_carries_the_flag(self):
        for key, rec in mac_argvs().items():
            if "--vision-reserve-mib" in key:          # the person wrote it: it stays in the arguments the Mac builder was given, as before
                continue
            for v in rec.values():
                if isinstance(v, list):
                    self.assertNotIn("--vision-reserve-mib", v, key)


class FitNumber(unittest.TestCase):
    def test_the_need_includes_the_picture_reader(self):
        with_pic = qwen4_fit.vram_need_gib("Balanced", qwen4_fit.DEFAULT_CONTEXT, vision=True, mtp=True, kv="int8")
        without = qwen4_fit.vram_need_gib("Balanced", qwen4_fit.DEFAULT_CONTEXT, vision=False, mtp=True, kv="int8")
        self.assertAlmostEqual(with_pic - without, qwen4_fit.VISION_GPU_GIB, places=6)

    def test_the_cards_on_each_side(self):
        why = qwen4_fit.vision_reserve_zero_why
        self.assertIsNotNone(why("Balanced", 12.0, "cuda", 131072, "int8", True))       # 5070 12 GB, the measured case
        self.assertIsNotNone(why("Compact", 12.0, "cuda", 131072, "int8", True))
        self.assertIsNotNone(why("Ultra", 24.0, "cuda", 131072, "int8", True))
        self.assertIsNone(why("Compact", 24.0, "cuda", 131072, "int8", True))             # holds it
        self.assertIsNotNone(why("Compact", 16.0, "cuda", 131072, "int8", True))          # the v3 Compact needs 18.8 GiB with the picture reader
        self.assertIsNone(why("Compact", 20.0, "cuda", 131072, "int8", True))
        self.assertIsNone(why("Balanced", 32.0, "cuda", 131072, "int8", True))
        self.assertIsNone(why("Ultra", 48.0, "cuda", 131072, "int8", True))
        self.assertIsNone(why("Balanced", None, "cuda", 131072, "int8", True))            # card not readable
        for backend in (None, "hip", "metal", "sycl"):
            self.assertIsNone(why("Balanced", 12.0, backend, 131072, "int8", True), backend)
        for build in ("UD-Q4_K_XL", "UD-IQ3_XXS", None):
            self.assertIsNone(why(build, 12.0, "cuda", 131072, "int8", True), build)

    def test_a_smaller_context_can_make_a_card_a_full_fit(self):
        why = qwen4_fit.vision_reserve_zero_why
        self.assertIsNotNone(why("Compact", 17.5, "cuda", 131072, "int8", True))
        self.assertIsNotNone(why("Compact", 17.0, "cuda", 8192, "int8", True))
        self.assertIsNone(why("Compact", 18.0, "cuda", 8192, "int8", True))


class TheStart(unittest.TestCase):
    def test_a_partial_fit_card_gets_the_flag_with_zero(self):
        for build, gib in (("Balanced", 12.0), ("Compact", 12.0), ("Ultra", 24.0), ("Balanced", 24.0)):
            a = start(build, gib)
            self.assertIn("--vision", a, (build, gib))
            self.assertEqual(value(a, "--vision-reserve-mib"), "0", (build, gib))
            self.assertEqual(a.count("--vision-reserve-mib"), 1)

    def test_a_full_fit_card_is_unchanged(self):
        for build, gib in (("Compact", 24.0), ("Compact", 20.0), ("Ultra", 48.0)):
            self.assertNotIn("--vision-reserve-mib", start(build, gib), (build, gib))

    def test_pictures_off_means_no_flag(self):
        self.assertNotIn("--vision-reserve-mib", start("Balanced", 12.0, vision=False))

    def test_a_released_engine_is_unchanged(self):
        self.assertNotIn("--vision-reserve-mib", start("Balanced", 12.0, engine_new=False))

    def test_unified_memory_and_the_other_backends_are_unchanged(self):
        self.assertNotIn("--vision-reserve-mib", start("Balanced", 12.0, unified=True))          # GB10 and the like
        self.assertNotIn("--vision-reserve-mib", start("Balanced", None))
        for backend in ("hip", "metal"):
            self.assertNotIn("--vision-reserve-mib", start("Balanced", 12.0, backend=backend), backend)

    def test_an_explicit_setting_wins_and_is_not_doubled(self):
        a = start("Balanced", 12.0, mine=("--vision-reserve-mib", "512"))
        self.assertEqual(a.count("--vision-reserve-mib"), 1)
        self.assertEqual(value(a, "--vision-reserve-mib"), "512")
        b = start("Compact", 24.0, mine=("--vision-reserve-mib", "256"))
        self.assertEqual(value(b, "--vision-reserve-mib"), "256")

    def test_a_cpu_reader_needs_no_reserve(self):
        self.assertNotIn("--vision-reserve-mib", start("Balanced", 12.0, mine=("--vision-device", "cpu")))

    def test_the_rest_of_the_argv_is_the_same_with_and_without(self):
        a = start("Balanced", 12.0)
        i = a.index("--vision-reserve-mib")
        with mock.patch.dict(qwen4_fit.VISION_RESERVE_ZERO_BUILDS, clear=True):
            self.assertEqual(a[:i] + a[i + 2:], start("Balanced", 12.0))


if __name__ == "__main__":
    if "--make-mac-golden" in sys.argv:
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(mac_argvs(), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print("wrote", GOLDEN, len(mac_argvs()), "argvs")
    else:
        unittest.main()
