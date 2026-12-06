import unittest
from unittest import mock

from strata_cli.launch import runner
from strata_cli.launch import settings as S
from strata_control.mac_memory import MemoryPlan


class MacMemoryLaunchTest(unittest.TestCase):
    def test_mac_memory_is_a_launch_choice(self):
        s = S.LaunchSettings(mac_memory="safe")
        self.assertIn("--mac-memory safe", S.flags_text(s))

    def test_mac_memory_plan_is_applied_to_the_launch_copy(self):
        plan = MemoryPlan("max", 12.0, 5.0, None, 5.0, True)
        base = {"args": [], "backend": "metal", "exe": "component:strata"}
        with mock.patch("strata_control.mac_memory.plan", return_value=plan):
            cfg = runner.derive_config(base, S.LaunchSettings(mac_memory="max"), bool_flags=frozenset(), ram_gb=16.0)
        self.assertEqual(cfg["env"]["STRATA_METAL_KEEP_FREE_GB"], "5.0")
        self.assertNotIn("STRATA_METAL_ARENA_GB", cfg["env"])
        self.assertEqual(cfg["ui_mac_memory"]["mode"], "max")
        self.assertEqual(cfg["ui_mac_memory"]["control_reserve_mb"], 300)

    def test_off_and_unsupported_hardware_keep_the_config_unchanged(self):
        base = {"args": [], "backend": "metal", "exe": "component:strata"}
        cfg = runner.derive_config(base, S.LaunchSettings(mac_memory="off"), bool_flags=frozenset(), ram_gb=16.0)
        self.assertNotIn("ui_mac_memory", cfg)
        self.assertNotIn("STRATA_METAL_KEEP_FREE_GB", cfg.get("env") or {})

    def test_inkling_mapped_weights_are_not_given_the_arena_mode(self):
        base = {"args": [], "backend": "metal", "exe": "component:strata-inkling"}
        cfg = runner.derive_config(base, S.LaunchSettings(mac_memory="max"), bool_flags=frozenset(), ram_gb=16.0)
        self.assertNotIn("ui_mac_memory", cfg)
        self.assertNotIn("STRATA_METAL_KEEP_FREE_GB", cfg.get("env") or {})


if __name__ == "__main__":
    unittest.main()
