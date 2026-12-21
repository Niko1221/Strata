"""Synthetic SMI, CUDA and ncx ordinals. No GPU, model files or drivers are required."""
import copy
import unittest
from unittest.mock import patch

from serve import nemochonk_kind as ncx, server
from serve.server_parts import engines
from strata_control import nvidia_pci as pci


def config(cards, peer=None, **kwargs):
    args = ["--model", "NemoChonk.strata", "--ctx", "8192"]
    if peer is not None:
        args += ["--peer-device", str(peer)]
    return {"arch": "nemochonk", "gpu": cards, "args": args, "args_written": list(args), **kwargs}


def runtime(cfg):
    with patch.object(ncx, "_ram_now", return_value=(0, 0)):
        return ncx.engine_args(cfg, announce=False)


def value(args, flag):
    return args[args.index(flag) + 1]


class NemoGpuRoute(unittest.TestCase):
    def test_server_does_not_redefine_the_layer_split_rule(self):
        self.assertIs(server.layer_split_of, engines.layer_split_of)
        self.assertIs(server.gpu_list, engines.gpu_list)
        cfg = config([1, 0])
        self.assertFalse(server.layer_split_of(cfg))
        self.assertEqual(server.ordered_gpus(cfg, scores={0: 1, 1: 100}), [1, 0])
        cfg.update(arch="", exe="component:strata-nemochonk")
        self.assertFalse(server.layer_split_of(cfg))
        self.assertTrue(server.layer_split_of({"arch": "qwen4", "gpu": [0, 1], "args": ["--native", "x"]}))
        self.assertNotIn("--peer-device", runtime(cfg))

    def test_physical_peer_zero_through_pci_mask_and_monitor(self):
        cfg = config([1, 0], 0)
        before = copy.deepcopy(cfg)
        hardware = pci.join_cards("0, 00000000:01:00.0\n1, 00000000:04:00.0",
                                  "0000:04:00.0 10 100\n0000:01:00.0 20 200")
        with patch.object(pci, "probe", return_value=hardware):
            child = server.child_env(cfg)
            self.assertEqual(child["CUDA_VISIBLE_DEVICES"], "0,1")
            monitor = pci.monitor_env(child)
        self.assertEqual(value(runtime(cfg), "--peer-device"), "1")
        self.assertEqual(server.monitored_gpu(server.gpu_list(cfg), monitor, "cuda"), 1)
        self.assertEqual(server.helper_gpus(cfg, monitor), [(0, "peer tier")])
        self.assertEqual(cfg, before)

    def test_roles_main_first_noncontiguous_smi_and_per_card_vram(self):
        cfg = config("4,2", 4, backend="cuda", gpu_roles={"0": "off", "4": "helper", "2": "main"},
                     vram_reserve_mib=2048)
        before = copy.deepcopy(cfg)
        hardware = pci.join_cards("2, 00000000:01:00.0\n4, 00000000:04:00.0",
                                  "0000:04:00.0 10 100\n0000:01:00.0 20 200")
        with patch.object(pci, "probe", side_effect=[hardware, hardware[::-1]]):
            child = server.child_env(cfg)
            self.assertEqual(child["CUDA_VISIBLE_DEVICES"], "1,0")
            monitor = pci.monitor_env(child)
        with patch.object(ncx, "_card_gib", side_effect=lambda i, amd: {2: 24.0, 4: 16.0}[i]):
            args = runtime(cfg)
        self.assertEqual(server.gpu_list(cfg), [2, 4])
        self.assertEqual(server.helper_gpus(cfg, monitor), [(4, "peer tier")])
        self.assertEqual(value(args, "--peer-device"), "1")
        self.assertEqual(float(value(args, "--vram-gib")), 22.0)
        self.assertEqual(float(value(args, "--vram-gib1")), 14.0)
        self.assertEqual(cfg, before)

    def test_user_ordinals_take_precedence_and_budget_the_named_peer(self):
        for source in ("user_args", "edited"):
            with self.subTest(source=source):
                cfg = config([4, 2, 7], 7)
                if source == "user_args":
                    cfg["user_args"] = ["--peer-device", "2"]
                else:
                    cfg["args"][-1] = "2"
                self.assertEqual(value(runtime(cfg), "--peer-device"), "2")
                self.assertEqual(ncx._gpu_indices(cfg), [4, 7])
                env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "4,2,7"}
                self.assertEqual(server.helper_gpus(cfg, env), [(7, "peer tier")])
        cfg = config([4, 2, 7], 2)
        self.assertEqual(value(runtime(cfg), "--peer-device"), "1")
        self.assertEqual(ncx._gpu_indices(cfg), [4, 2])
        cfg["env"] = {"CUDA_VISIBLE_DEVICES": "0,1,2"}
        self.assertEqual(value(runtime(cfg), "--peer-device"), "2")

    def test_stale_plan_and_edited_gpu_list_cannot_reenable_an_off_card(self):
        cfg = config([4, 2], 2, gpu_roles={"0": "off", "2": "main", "4": "helper"})
        self.assertEqual(server.gpu_list(cfg), [2, 4])
        self.assertEqual(value(runtime(cfg), "--peer-device"), "1")
        cfg["gpu"] = [2, 4]
        self.assertEqual(server.gpu_list(cfg), [2, 4])  # a hand-edited order wins over saved roles
        cfg["gpu"] = 4
        self.assertNotIn("--peer-device", runtime(cfg))
        cfg.update(gpu=None, gpu_roles={"4": "off", "2": "off"}, gpu_none=True)
        self.assertEqual(server.gpu_list(cfg), [])
        self.assertNotIn("--peer-device", runtime(cfg))

    def test_gguf_and_hip_keep_their_own_routes(self):
        for backend, model in (("cuda", "NemoChonk.gguf"), ("hip", "NemoChonk.strata")):
            with self.subTest(backend=backend):
                cfg = config([4, 2], 4, backend=backend, gpu_roles={"2": "main", "4": "helper"})
                cfg["args"][1] = model
                self.assertIsNone(ncx.cuda_pack_route(cfg))
                self.assertEqual(server.gpu_list(cfg), [4, 2])
                self.assertEqual(value(runtime(cfg), "--peer-device"), "4")


if __name__ == "__main__":
    unittest.main()
