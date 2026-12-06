"""The Inkling-2-Mini opt-in fast kernel set (owner 2026-11-30): `strata launch --fast-kernels` writes STRATA_INK_FAST_KERNELS=1.
Terminal only (the app's mirror of the speed switches is unchanged); OFF by default and never the default.  The engine runs the card's whole fast set on a Radeon
AI PRO R9700 and prints one line on any other card (engine/src/inkling2/ink_main.cpp)."""
import unittest

from strata_control import speed_switches as ss

R9700 = [{"name": "AMD Radeon AI PRO R9700", "vendor": "amd", "arch": "gfx1201"}]
RX9070 = [{"name": "AMD Radeon RX 9070 XT", "vendor": "amd", "arch": "gfx1201"}]
CUDA = [{"name": "NVIDIA GeForce RTX 5070", "vendor": "nvidia", "arch": "120", "vram_gb": 12.0}]
INK = {"arch": "inkling2_loop"}


class FastKernelsSwitch(unittest.TestCase):
    def test_it_is_a_terminal_only_row_that_is_off_by_default(self):
        sw = ss.BY_ID["inkling_fast_kernels"]
        self.assertTrue(sw.terminal_only)
        self.assertEqual(sw.default, "off")
        self.assertNotIn("inkling_fast_kernels", [s.id for s in ss.app_switches()])
        self.assertEqual(dict(sw.env), {"STRATA_INK_FAST_KERNELS": "1"})
        self.assertFalse(ss.is_on({}, sw))
        self.assertTrue(ss.is_on({"STRATA_INK_FAST_KERNELS": "1"}, sw))
        self.assertEqual(ss.set_switch({"A": "1"}, sw, True), {"A": "1", "STRATA_INK_FAST_KERNELS": "1"})
        self.assertEqual(ss.set_switch({"STRATA_INK_FAST_KERNELS": "1", "A": "1"}, sw, False), {"A": "1"})

    def test_it_applies_to_inkling_on_a_radeon_ai_pro_r9700_only(self):
        shows = lambda cfg, gpus, backend: "inkling_fast_kernels" in [s.id for s in ss.applicable(cfg, gpus, backend)]   # noqa: E731
        self.assertTrue(shows(INK, R9700, "hip"))
        self.assertFalse(shows(INK, RX9070, "hip"))
        self.assertFalse(shows(INK, CUDA, "cuda"))
        self.assertFalse(shows(INK, R9700, "cuda"))
        self.assertFalse(shows({}, R9700, "hip"))                                          # a Qwen config
        self.assertFalse(shows({"arch": "qwen35moe"}, R9700, "hip"))

    def test_the_default_start_sets_nothing_for_it(self):
        self.assertNotIn("STRATA_INK_FAST_KERNELS", ss.ENGINE_START_DEFAULTS)
        self.assertNotIn("STRATA_INK_FAST_KERNELS", ss.engine_env_defaults({}))


if __name__ == "__main__":
    unittest.main()
