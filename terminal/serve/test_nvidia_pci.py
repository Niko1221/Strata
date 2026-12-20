"""No GPUs needed. CUDA order, NVML order and the requested stage order can all differ."""
import unittest
from unittest.mock import patch

from serve import server
from strata_control import nvidia_pci as pci


class NvidiaPci(unittest.TestCase):
    def test_reverse_and_mask(self):
        smi = "0, 00000000:01:00.0\n1, 00000000:04:00.0"
        cards = pci.join_cards(smi, "0000:04:00.0 10 100\n0000:01:00.0 20 200")
        self.assertEqual([card.index for card in cards], [1, 0])
        env = {"CUDA_VISIBLE_DEVICES": "0,1"}
        with patch.object(pci, "probe", return_value=cards):
            self.assertEqual(pci.mask([0, 1]), "1,0")
            self.assertEqual(server.child_env({"backend": "cuda", "gpu": [1, 0], "gpu_order": "as_given"})["CUDA_VISIBLE_DEVICES"], "0,1")
            projected = pci.monitor_env(env)
            self.assertEqual(server.monitored_gpu([], projected, "cuda"), 1)
            self.assertEqual(server.helper_gpus({"args": ["--peer-device", "1"]}, projected), [(0, "peer tier")])
            self.assertEqual(env, {"CUDA_VISIBLE_DEVICES": "0,1"})
            self.assertEqual(server.gpu_speed_scores([0, 1]), {1: 1000, 0: 4000})

    def test_domains_duplicates_missing_and_hidden(self):
        self.assertEqual(pci.bus_id("000000AB:0A:1F.7"), "00ab:0a:1f.7")
        smi = "2, 00000000:01:00.0\n4, 00000001:01:00.0"
        self.assertEqual(pci.join_cards(smi, "0001:01:00.0 3 5")[0].index, 4)
        for invalid in ["0000:02:00.0", "0001:01:00.0 3 5\n0001:01:00.0", "N/A"]:
            with self.assertRaises(ValueError):
                pci.join_cards(smi, invalid + " 3 5")
        with self.assertRaises(ValueError):
            pci.join_cards(smi + "\n3, 0000:01:00.0", "")
        with patch.object(pci.subprocess, "run", side_effect=OSError):
            self.assertEqual(pci.probe({"CUDA_VISIBLE_DEVICES": ""}), [])
            self.assertEqual(pci.mask([1, 0]), "1,0")
            self.assertEqual(pci.monitor_env({"OTHER": "x"}), {"OTHER": "x"})
