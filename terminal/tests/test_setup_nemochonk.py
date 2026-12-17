import sys
import unittest
from pathlib import Path

TERMINAL_DIR = Path(__file__).resolve().parents[1]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import nemochonk_kind
from strata_control import nemochonk_family, nemochonk_fit, shape_engine


class TestNemochonkTui(unittest.TestCase):
    def test_shape_engine(self):
        self.assertIn(shape_engine.NEMOCHONK_SHAPE, shape_engine.CUSTOM_SHAPES)
        self.assertTrue(shape_engine.exe_name(shape_engine.NEMOCHONK_SHAPE).startswith("strata-nemochonk"))

    def test_asymmetric_dual_gpu_plan_puts_stronger_primary(self):
        # Order reversed: 4060 Ti first, 5080 second -> 5080 (index 1) must become primary, 4060 Ti (index 0) peer
        gpus = [
            {"index": 0, "name": "RTX 4060 Ti", "compute_cap": "8.9", "vram_gb": 16},
            {"index": 1, "name": "RTX 5080", "compute_cap": "12.0", "vram_gb": 16},
        ]
        plan = nemochonk_fit.plan_nemochonk(gpus, ram_gb=95.0, ctx=8192, mtp=True)
        self.assertEqual(plan["mode"], "peer_direct")
        self.assertIn("--peer-device", plan["args"])
        self.assertEqual(plan["args"][plan["args"].index("--gpu-ids") + 1], "1")
        self.assertEqual(plan["args"][plan["args"].index("--peer-device") + 1], "0")
        self.assertEqual(plan["args"][plan["args"].index("--peer-direct") + 1], "1")
        self.assertEqual(plan["args"][plan["args"].index("--mtp") + 1], "1")

    def test_symmetric_dual_gpu_uses_split_pipeline(self):
        gpus = [
            {"index": 0, "name": "RTX 3090", "compute_cap": "8.6", "vram_gb": 24},
            {"index": 1, "name": "RTX 3090", "compute_cap": "8.6", "vram_gb": 24},
        ]
        plan = nemochonk_fit.plan_nemochonk(gpus, ram_gb=128.0)
        self.assertEqual(plan["mode"], "split_pipeline")
        self.assertIn("--gpus", plan["args"])
        self.assertEqual(plan["args"][plan["args"].index("--gpus") + 1], "2")

    def test_gguf_disables_mtp_in_run_config(self):
        gpus = [{"index": 0, "name": "RTX 5080", "compute_cap": "12.0", "vram_gb": 16}]
        cfg = nemochonk_family.build_run_config(
            r"D:\StrataModels\NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M-00001-of-00002.gguf",
            r"d:\test\Strata-nemochonk\build-nemochonk\strata-nemochonk.exe",
            gpus,
            ram_gb=95.0,
        )
        self.assertEqual(cfg["arch"], "nemochonk")
        self.assertFalse(cfg["mtp"])
        self.assertTrue(nemochonk_kind.is_nemochonk(cfg))
        self.assertIn("--serve", nemochonk_kind.engine_args(cfg))


if __name__ == "__main__":
    unittest.main()
