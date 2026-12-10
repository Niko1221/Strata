"""Qwen4 .strata tier on AMD (HIP) with pictures on: the Control passes `--vision-device cpu` where the owner rule of
strata_control/vision_reader.py puts the picture reader on the processor (a card under 23.5 GiB), and where the card's memory cannot be read.

From 23.5 GiB the engine's own default stays (the reader on the card).  `--vision-reserve-mib 0`, CUDA's answer to the same problem, is never passed on
HIP: on a Radeon AI PRO R9700 it made the first picture fail with "out of memory" (serve/qwen4_kind._with_hip_vision_reader has the measurements).
CUDA, Metal and Intel Arc starts are unchanged, and so is a `--vision-device` the person wrote.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))                       # terminal/

from serve import qwen4_kind                                     # noqa: E402
from strata_control import drafting, qwen4_family                # noqa: E402

GIB = 1024.0


def start(build="Ultra", card_mib=None, *, backend="hip", vision=True, mine=(), engine_new=True):
    """The engine argv of a standalone-host start (the reader asked for, the engine answering that it reads pictures).  card_mib: what
    drafting.card_vram_mib says about the card (None: it cannot be read)."""
    setup = qwen4_family.engine_args(f"/m/Qwen4-35B-A3B-{build}.strata", ple="/m/ple.gguf", ctx=131072, device=0, backend=backend)
    args = list(setup) + (["--vision", "/m/Qwen4-35B-A3B-Vision.strata"] if vision else []) + list(mine)
    cfg = {"model_name": qwen4_family.model_key(build), "backend": backend, "args": args}
    with mock.patch.object(qwen4_family, "engine_has", lambda feature, components=None: engine_new), \
            mock.patch.object(qwen4_family, "card_vram_gib", lambda device=None, models=None: (card_mib or 0) / GIB or None), \
            mock.patch.object(qwen4_family, "card_is_unified", lambda device=None: False), \
            mock.patch.object(qwen4_family, "vision_ready", lambda build=None, backend=None: True), \
            mock.patch.object(qwen4_kind, "engine_reads_pictures", lambda exe=None, cfg=None: True), \
            mock.patch.object(qwen4_family, "vram_reserve_args", lambda *a, **k: []), \
            mock.patch.object(drafting, "card_vram_mib", lambda cfg, backend, archs=None: card_mib):
        return qwen4_kind.strata_engine_args(cfg, announce=False)


def value(args, flag):
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


class HipReader(unittest.TestCase):
    def test_a_card_under_the_rule_reads_on_the_processor(self):
        for build in ("Compact", "Balanced", "Ultra"):
            for gib in (12.0, 16.0, 20.0, 23.0):
                a = start(build, gib * GIB)
                self.assertEqual(value(a, "--vision-device"), "cpu", (build, gib))
                self.assertEqual(a.count("--vision-device"), 1)

    def test_a_card_of_24_gib_or_more_keeps_the_engines_default(self):
        for gib in (24.0, 32.0, 48.0):
            self.assertNotIn("--vision-device", start("Ultra", gib * GIB), gib)

    def test_an_unreadable_card_is_the_safe_side(self):
        self.assertEqual(value(start("Ultra", None), "--vision-device"), "cpu")      # Windows, several cards, a card that does not answer

    def test_never_the_cuda_reserve_flag(self):
        for card in (None, 12.0 * GIB, 20.0 * GIB, 32.0 * GIB):
            self.assertNotIn("--vision-reserve-mib", start("Ultra", card), card)

    def test_the_persons_own_choice_stays(self):
        for mine in ("gpu", "cpu", "auto"):
            a = start("Ultra", 12.0 * GIB, mine=("--vision-device", mine))
            self.assertEqual(a.count("--vision-device"), 1, mine)
            self.assertEqual(value(a, "--vision-device"), mine)

    def test_pictures_off_means_no_flag(self):
        self.assertNotIn("--vision-device", start("Ultra", 12.0 * GIB, vision=False))

    def test_the_rest_of_the_argv_is_unchanged(self):
        a = start("Balanced", 12.0 * GIB)
        b = start("Balanced", 32.0 * GIB)
        i = a.index("--vision-device")
        self.assertEqual(a[:i] + a[i + 2:], b)

    def test_the_other_backends_are_unchanged(self):
        for backend in ("cuda", "metal", "sycl"):
            self.assertNotIn("--vision-device", start("Balanced", 12.0 * GIB, backend=backend), backend)


if __name__ == "__main__":
    unittest.main()
