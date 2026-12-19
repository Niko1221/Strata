"""The AMD card HIP_VISIBLE_DEVICES chose (gpu_roles.env_amd_card): setup names it in the run config and the picture rule reads its memory, so the engine, the
picture reader and the server's HIP_VISIBLE_DEVICES stay on the card the person chose (an RX 6900 XT beside an RX 7900 XTX: the 16 GB card keeps the CPU reader)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from strata_control import gpu_roles


def topology(nodes: list[tuple[int, int]]) -> str:
    """A /sys tree with KFD nodes: (gfx_target_version, drm_render_minor) each; version 0 is a CPU node."""
    root = Path(tempfile.mkdtemp())
    base = root / "class/kfd/kfd/topology/nodes"
    for i, (gfx, minor) in enumerate(nodes):
        d = base / str(i)
        d.mkdir(parents=True)
        simd = 0 if gfx == 0 else 192
        (d / "properties").write_text(f"cpu_cores_count 0\nsimd_count {simd}\ngfx_target_version {gfx}\ndrm_render_minor {minor}\n")
    return str(root)


RIG = [(0, 0), (110000, 128), (100300, 129)]          # a CPU node, the RX 7900 XTX (renderD128, HIP 0), the RX 6900 XT (renderD129, HIP 1)


class EnvAmdCard(unittest.TestCase):
    def test_nothing_set_names_no_card(self):
        self.assertEqual(gpu_roles.env_amd_card([0, 1], {}, topology(RIG)), (None, ""))

    def test_hip_visible_devices_names_the_first_visible_card(self):
        sysfs = topology(RIG)
        self.assertEqual(gpu_roles.env_amd_card([0, 1], {"HIP_VISIBLE_DEVICES": "1"}, sysfs), (1, "HIP_VISIBLE_DEVICES"))
        self.assertEqual(gpu_roles.env_amd_card([0, 1], {"HIP_VISIBLE_DEVICES": "1,0"}, sysfs), (1, "HIP_VISIBLE_DEVICES"))
        self.assertEqual(gpu_roles.env_amd_card([0, 1], {"HIP_VISIBLE_DEVICES": "0"}, sysfs), (0, "HIP_VISIBLE_DEVICES"))
        self.assertEqual(gpu_roles.env_amd_card([0, 1], {"HIP_VISIBLE_DEVICES": "5"}, sysfs), (None, ""))   # no such card
        self.assertEqual(gpu_roles.env_amd_card([0, 1], {"HIP_VISIBLE_DEVICES": "-1"}, sysfs), (None, ""))

    def test_rocr_visible_devices_is_left_as_it_was(self):
        self.assertEqual(gpu_roles.env_amd_card([0, 1], {"ROCR_VISIBLE_DEVICES": "1", "HIP_VISIBLE_DEVICES": "0"}, topology(RIG)), (None, ""))

    def test_a_card_the_list_leaves_out_keeps_the_numbering(self):
        """The 9070 XT box: HIP 0 is the 9070 XT, HIP 1 the built-in 610M; a list without the iGPU still numbers the cards as HIP does."""
        sysfs = topology([(0, 0), (120001, 128), (100306, 129)])
        self.assertEqual(gpu_roles.env_amd_card([0], {"HIP_VISIBLE_DEVICES": "0"}, sysfs), (0, "HIP_VISIBLE_DEVICES"))
        self.assertEqual(gpu_roles.env_amd_card([0], {"HIP_VISIBLE_DEVICES": "1"}, sysfs), (None, ""))       # the iGPU: not a card of the list

    def test_without_a_topology_the_list_is_hips_order(self):
        missing = str(Path(tempfile.mkdtemp()) / "none")
        self.assertEqual(gpu_roles.env_amd_card([0, 1], {"HIP_VISIBLE_DEVICES": "1"}, missing), (1, "HIP_VISIBLE_DEVICES"))


class PictureRuleCard(unittest.TestCase):
    def computer(self):
        from strata_cli.launch.catalog import Computer
        return Computer(ram_gb=150, engine_vendor="amd", gpus=[
            {"index": 0, "name": "AMD Radeon RX 7900 XTX", "vram_gb": 24.0, "vendor": "amd", "arch": "gfx1100"},
            {"index": 1, "name": "AMD Radeon RX 6900 XT", "vram_gb": 16.0, "vendor": "amd", "arch": "gfx1030"}])

    def test_the_card_the_environment_chose_is_the_one_measured(self):
        from unittest import mock
        comp = self.computer()
        with mock.patch.object(gpu_roles, "env_amd_card", return_value=(1, "HIP_VISIBLE_DEVICES")):
            self.assertEqual(comp.engine_card_vram_gb, 16.0)
        with mock.patch.object(gpu_roles, "env_amd_card", return_value=(None, "")):
            self.assertEqual(comp.engine_card_vram_gb, 24.0)                 # nothing chosen: the largest card, as before
        self.assertEqual(comp.main_vram_gb, 24.0)


HW_RIG = {"ram_gb": 150.0, "os": "Test OS", "disk_free_gb": 5000.0, "cpu": {"avx2": True, "name": "test cpu"},
          "gpus": [{"index": 0, "name": "AMD Radeon RX 7900 XTX", "vram_gb": 24.0, "usable": True, "vendor": "amd", "arch": "gfx1100"},
                   {"index": 1, "name": "AMD Radeon RX 6900 XT", "vram_gb": 16.0, "usable": True, "vendor": "amd", "arch": "gfx1030"}]}


class LaunchFollowsTheEnvironment(unittest.TestCase):
    """A config setup wrote for card 0 ("gpus_asked" is set even for setup's own pick on a two-card AMD PC) must not hold a start under HIP_VISIBLE_DEVICES=1 on
    card 0: launch passes the environment's card to setup and says so."""

    def runner(self):
        from strata_cli.launch import settings as S
        from strata_cli.launch.runner import Runner
        from tests.terminal.launch_support import catalog
        r = Runner(S.LaunchSettings(family="qwen", model="IQ3_XXS", context=32768, vision="on"), catalog=catalog(HW_RIG))
        r.catalog.engine_vendor = lambda hw=None: "amd"
        return r

    def test_the_environment_card_wins_over_the_remembered_one(self):
        from unittest import mock
        from tests.terminal.launch_support import Home
        base = {"exe": "x", "args": [], "gpu": 0, "gpus_asked": True}
        with Home(), mock.patch.object(gpu_roles, "env_amd_card", return_value=(1, "HIP_VISIBLE_DEVICES")):
            r = self.runner()
            with mock.patch.object(type(r), "installed_state", return_value=(Path("/x.json"), None)), \
                    mock.patch("strata_cli.launch.runner.read_config", return_value=base):
                self.assertEqual(r.installed_card_args(), ["--gpu", "1"])
            r.say_remembered_cards(base)
            self.assertEqual(len(r.notices), 1)
            self.assertIn("card 1 (AMD Radeon RX 6900 XT): HIP_VISIBLE_DEVICES chooses it", r.notices[0])
            self.assertEqual(r.catalog.picture_default(True), "cpu")              # the 16 GB card: the CPU reader
            split = self.runner()
            split.say_remembered_cards({**base, "gpu": [0, 1]})                   # a chosen two-card split is kept and not contradicted
            self.assertNotIn("chooses it", " ".join(split.notices))
            with mock.patch.object(type(split), "installed_state", return_value=(Path("/x.json"), None)), \
                    mock.patch("strata_cli.launch.runner.read_config", return_value={**base, "gpu": [0, 1]}):
                self.assertEqual(split.installed_card_args(), ["--gpus", "0,1"])

    def test_a_config_for_the_other_card_runs_setup_again(self):
        """"already installed with these choices" reused a config setup wrote for card 0: the server then set HIP_VISIBLE_DEVICES=0 and kept the GPU reader."""
        import json
        from unittest import mock
        from tests.terminal.launch_support import Home
        with Home():
            folder = Path(tempfile.mkdtemp())
            cfg = folder / "run.json"
            with mock.patch.object(gpu_roles, "env_amd_card", return_value=(1, "HIP_VISIBLE_DEVICES")):
                r = self.runner()
                for gpu, moved in ((0, True), ([0], True), (1, False), ([0, 1], False), (None, False)):
                    cfg.write_text(json.dumps({"exe": "x", "args": [], "gpu": gpu, "gpus_asked": True}), encoding="utf-8")
                    self.assertEqual(r.env_card_moved(cfg), moved, gpu)
                cfg.write_text(json.dumps({"exe": "x", "args": [], "gpu": 0, "gpu_roles": {"0": "main", "1": "off"}}), encoding="utf-8")
                self.assertFalse(r.env_card_moved(cfg))                          # roles were chosen: kept
                cfg.write_text(json.dumps({"exe": "x", "args": [], "gpu": 0}), encoding="utf-8")
                named = self.runner()
                named.s.gpus = [0]
                self.assertFalse(named.env_card_moved(cfg))                      # --gpu 0 on this launch
            with mock.patch.object(gpu_roles, "env_amd_card", return_value=(None, "")):
                self.assertFalse(self.runner().env_card_moved(cfg))

    def test_nothing_chosen_keeps_the_remembered_card_and_the_largest_card_rule(self):
        from unittest import mock
        from tests.terminal.launch_support import Home
        base = {"exe": "x", "args": [], "gpu": 0, "gpus_asked": True}
        with Home(), mock.patch.object(gpu_roles, "env_amd_card", return_value=(None, "")):
            r = self.runner()
            with mock.patch.object(type(r), "installed_state", return_value=(Path("/x.json"), None)), \
                    mock.patch("strata_cli.launch.runner.read_config", return_value=base):
                self.assertEqual(r.installed_card_args(), ["--gpu", "0"])
            self.assertEqual(r.catalog.picture_default(True), "gpu")              # the 24 GB card, as before


if __name__ == "__main__":
    unittest.main()
