"""L15 (v0.2.49) P0 NemoChonk Multi-GPU regression tests (#12841, #12880, #12887):
- #12841: 4-GPU rig (e.g. 5060 Ti #0 + 3090 #1 + 5090 #2 + 3060 #3) picks actual lead+peer ([2, 1]) and rewrites
  --peer-device to visible CUDA ordinal "1" both in setup.py (with and without _roles) and in serve/nemochonk_kind.py.
- #12887: 2x Quadro P6000 (2x24 GB) NemoChonk Ultra emits --peer-device 1 in serve/nemochonk_kind.py & runner.apply_cards.
- #12880: 3x RTX 3090 (1 Main + 2 Helpers) via --gpu-roles or --gpu 0,1,2 emits --peer-device 1 and NEVER layer_split="auto".
- Dropping from 2 GPUs to 1 GPU strips stale --peer-device / --peer-pool cleanly.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import nemochonk_kind, server  # noqa: E402
from strata_cli.launch import runner as launch_runner  # noqa: E402
from strata_control import gpu_roles, nemochonk_family as NF, nemochonk_fit as NFIT  # noqa: E402


class TestNemoChonkMultiGpuP0(unittest.TestCase):
    def test_12841_four_gpu_rig_exposes_lead_and_peer_indices_and_visible_ordinal_1(self):
        """#12841: On a 4-GPU mixed rig, launch_plan picks the two largest cards ([2, 1]) and serve normalizes physical --peer-device 2 -> 1."""
        cards = [
            {"index": 0, "name": "RTX 5060 Ti", "vram_gb": 16.0, "arch": "120"},
            {"index": 1, "name": "RTX 3090", "vram_gb": 24.0, "arch": "86"},
            {"index": 2, "name": "RTX 5090", "vram_gb": 32.0, "arch": "120"},
            {"index": 3, "name": "RTX 3060", "vram_gb": 12.0, "arch": "86"},
        ]
        plan = NFIT.launch_plan("Ultra", cards, 128.0, backend="cuda", ctx=65536)
        self.assertEqual(plan["lead_gpu_index"], 2)
        self.assertEqual(plan["peer_gpu_index"], 1)
        self.assertIn("--peer-device", plan["args"])

        # Simulate a stale v0.2.48 saved config that wrote physical --peer-device 2 while cfg["gpu"]=[2, 1]
        stale_cfg = {
            "exe": "component:strata-nemochonk",
            "arch": "nemochonk",
            "backend": "cuda",
            "gpu": [2, 1],
            "args": ["--model", "NemoChonk-Nano-95B-Ultra.strata", "--ctx", "65536", "--peer-device", "2"],
        }
        with mock.patch.object(nemochonk_kind, "memory_args", side_effect=lambda x, *a, **kw: x):
            served = nemochonk_kind.engine_args(stale_cfg, "strata-nemochonk", announce=False)
        self.assertEqual(served[served.index("--peer-device") + 1], "1")
        with mock.patch.dict(server.os.environ, {}, clear=True):
            env = server.child_env(stale_cfg)
        self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), "2,1")

    def test_12887_two_p6000_ultra_emits_peer_device_1(self):
        """#12887: 2x Quadro P6000 (2x24 GB) NemoChonk Ultra must receive --peer-device 1 even if saved args omitted it."""
        cfg = {
            "exe": "component:strata-nemochonk",
            "arch": "nemochonk",
            "backend": "cuda",
            "gpu": [0, 1],
            "gpus_asked": True,
            "args": ["--model", "NemoChonk-Nano-95B-Ultra.strata", "--ctx", "65536"],
        }
        with mock.patch.object(nemochonk_kind, "memory_args", side_effect=lambda x, *a, **kw: x):
            served = nemochonk_kind.engine_args(cfg, "strata-nemochonk", announce=False)
        self.assertIn("--peer-device", served)
        self.assertEqual(served[served.index("--peer-device") + 1], "1")

    def test_12880_three_3090_main_plus_two_helpers_sets_peer_device_1_and_no_layer_split(self):
        """#12880: 3x RTX 3090 (1 Main + 2 Helpers) via apply_cards (roles dict AND list) sets --peer-device 1 and never layer_split."""
        cards = [
            {"index": 0, "name": "RTX 3090", "vram_gb": 24.0, "vendor": "nvidia"},
            {"index": 1, "name": "RTX 3090", "vram_gb": 24.0, "vendor": "nvidia"},
            {"index": 2, "name": "RTX 3090", "vram_gb": 24.0, "vendor": "nvidia"},
        ]
        roles_payload = gpu_roles.mirror({0: "main", 1: "helper", 2: "helper"}, cards)
        cfg_roles = {
            "exe": "component:strata-nemochonk",
            "arch": "nemochonk",
            "backend": "cuda",
            "args": ["--model", "NemoChonk-Nano-95B-Ultra.strata", "--ctx", "65536"],
        }
        launch_runner.apply_cards(cfg_roles, roles_payload)
        self.assertNotIn("layer_split", cfg_roles)
        self.assertEqual(cfg_roles["gpu"][0], 0)  # Main card FIRST for non-split engine
        self.assertIn("--peer-device", cfg_roles["args"])
        self.assertEqual(cfg_roles["args"][cfg_roles["args"].index("--peer-device") + 1], "1")

        # Also plain list [0, 1, 2] via --gpu 0,1,2
        cfg_list = {
            "exe": "component:strata-nemochonk",
            "arch": "nemochonk",
            "backend": "cuda",
            "args": ["--model", "NemoChonk-Nano-95B-Ultra.strata", "--ctx", "65536"],
        }
        launch_runner.apply_cards(cfg_list, [0, 1, 2])
        self.assertNotIn("layer_split", cfg_list)
        self.assertIn("--peer-device", cfg_list["args"])
        self.assertEqual(cfg_list["args"][cfg_list["args"].index("--peer-device") + 1], "1")

        # Dropping back to 1 GPU strips stale --peer-device / --peer-pool cleanly
        launch_runner.apply_cards(cfg_list, [0])
        self.assertNotIn("--peer-device", cfg_list["args"])
        self.assertNotIn("--peer-pool", cfg_list["args"])

        # And serve/nemochonk_kind strips stale non-override --peer-device when cfg["gpu"] is reduced to 1 GPU
        stale_one = {
            "exe": "component:strata-nemochonk",
            "arch": "nemochonk",
            "backend": "cuda",
            "gpu": 0,
            "args": ["--model", "NemoChonk-Nano-95B-Ultra.strata", "--ctx", "65536", "--peer-device", "1", "--peer-pool"],
        }
        with mock.patch.object(nemochonk_kind, "memory_args", side_effect=lambda x, *a, **kw: x):
            served_one = nemochonk_kind.engine_args(stale_one, "strata-nemochonk", announce=False)
        self.assertNotIn("--peer-device", served_one)
        self.assertNotIn("--peer-pool", served_one)

    def test_explicit_tp2_does_not_get_clashing_peer_device(self):
        cfg_tp = {
            "exe": "component:strata-nemochonk",
            "arch": "nemochonk",
            "backend": "cuda",
            "gpu": [0, 1],
            "args": ["--model", "NemoChonk-Nano-95B-Ultra.strata", "--ctx", "65536", "--tp", "2"],
        }
        with mock.patch.object(nemochonk_kind, "memory_args", side_effect=lambda x, *a, **kw: x):
            served = nemochonk_kind.engine_args(cfg_tp, "strata-nemochonk", announce=False)
        self.assertNotIn("--peer-device", served)
        self.assertEqual(served[served.index("--tp") + 1], "2")

    def test_12883_ram_budget_gib_respected_for_nemochonk_ncx(self):
        from strata_cli.launch import settings as S
        s = S.LaunchSettings(family="nemochonk", model="Compact", ram_budget=32.0)
        self.assertEqual(S.check_ling32(s, vram_gb=24.0, ram_gb=64.0), [])
        base = {
            "exe": "component:strata-nemochonk",
            "arch": "nemochonk",
            "backend": "cuda",
            "gpu": 0,
            "args": ["--model", "NemoChonk-Nano-95B-A7B-Compact.strata", "--ctx", "65536"],
        }
        derived = launch_runner.derive_config(base, s, bool_flags=frozenset())
        self.assertEqual(derived.get("nemochonk_ram_budget_gib"), 32.0)
        with mock.patch.object(nemochonk_kind, "_ram_now", return_value=(128.0, 96.0)), \
             mock.patch.object(nemochonk_kind, "_card_gib", return_value=24.0):
            margs = nemochonk_kind.memory_args(list(derived["args"]), derived, [])
        self.assertIn("--ram-gib", margs)
        self.assertLessEqual(float(margs[margs.index("--ram-gib") + 1]), 32.0)

    def test_12887_migrated_dual_gpu_cuda_emits_peer_pool_above_36_gib(self):
        # L16B / #12887: migrated 2-GPU CUDA config without peer_pool=True and >= 36 GiB combined VRAM
        # emits BOTH --peer-device 1 AND --peer-pool on non-vram tiers so GPU1 is never left empty.
        migrated = {
            "exe": "component:strata-nemochonk",
            "arch": "nemochonk",
            "backend": "cuda",
            "gpu": [2, 0],  # non-sequential physical nvidia-smi indices (#12841)
            "args": ["--model", "NemoChonk-Nano-95B-A7B-Compact.strata", "--ctx", "65536"],
        }
        vrams = {2: 24.0, 0: 16.0}  # 40 GiB combined >= 36 GiB
        with mock.patch.object(nemochonk_kind, "_card_gib", side_effect=lambda idx, amd=False, **kw: vrams.get(idx)), \
             mock.patch.object(nemochonk_kind, "memory_args", side_effect=lambda x, *a, **kw: x):
            served = nemochonk_kind.engine_args(migrated, "strata-nemochonk", announce=False)
        self.assertIn("--peer-device", served)
        self.assertEqual(served[served.index("--peer-device") + 1], "1")
        self.assertIn("--peer-pool", served)

        # Already-VRAM-tier config keeps --peer-device 1 without forcing --peer-pool
        vram_tier = {**migrated, "nemochonk_tier": "vram"}
        with mock.patch.object(nemochonk_kind, "_card_gib", side_effect=lambda idx, amd=False, **kw: vrams.get(idx)), \
             mock.patch.object(nemochonk_kind, "memory_args", side_effect=lambda x, *a, **kw: x):
            served_v = nemochonk_kind.engine_args(vram_tier, "strata-nemochonk", announce=False)
        self.assertIn("--peer-device", served_v)
        self.assertEqual(served_v[served_v.index("--peer-device") + 1], "1")
        self.assertNotIn("--peer-pool", served_v)

        # Combined VRAM < 36 GiB without peer_pool=True emits --peer-device 1 only (no auto --peer-pool)
        small = {2: 16.0, 0: 12.0}  # 28 GiB < 36 GiB
        with mock.patch.object(nemochonk_kind, "_card_gib", side_effect=lambda idx, amd=False, **kw: small.get(idx)), \
             mock.patch.object(nemochonk_kind, "memory_args", side_effect=lambda x, *a, **kw: x):
            served_s = nemochonk_kind.engine_args(migrated, "strata-nemochonk", announce=False)
        self.assertIn("--peer-device", served_s)
        self.assertEqual(served_s[served_s.index("--peer-device") + 1], "1")
        self.assertNotIn("--peer-pool", served_s)


if __name__ == "__main__":
    unittest.main()
