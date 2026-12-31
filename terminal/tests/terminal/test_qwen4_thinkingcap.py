"""Qwen4 community bundles with the PLE table in shard 1."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import models, qwen4_family as q4
from tests.terminal.test_own_files import gguf_bytes


class ThinkingCapBundle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.paths = [self.folder / f"ThinkingCap-Qwen4-35B-A3B-IQ4_XS-{i:05d}-of-00003.gguf"
                      for i in range(1, 4)]
        for path in self.paths:
            path.write_bytes(gguf_bytes(["IQ4_XS"]))

    def plan(self, *, ple_in_first: bool = True):
        original = models.inspect_metadata
        counts = [300, 300, 312]
        payloads = [13_427_065_568, 12_942_056_384, 5_667_419_008]
        experts = [
            {"IQ4_XS": 1, "Q4_K": 1, "Q5_K": 1},
            {"IQ4_XS": 1},
            {"Q4_K": 1, "Q5_K": 1},
        ]

        def inspect(path):
            info = original(path)
            index = self.paths.index(Path(path))
            info["tensor_count_scanned"] = counts[index]
            info["payload_bytes_required"] = payloads[index]
            info["expert_tensor_types"] = experts[index]
            return info

        header = {"ok": True, "single_file_bundle": ple_in_first}
        with mock.patch.object(models, "inspect_metadata", side_effect=inspect), \
                mock.patch.object(q4, "validate_gguf_header_before_copy", return_value=header), \
                mock.patch.object(q4, "split_shards_complete", return_value=True):
            return models.plan_import(str(self.folder))

    def test_renamed_three_shard_bundle_is_selected(self):
        plan = self.plan()
        self.assertEqual(plan["issues"], [])
        self.assertEqual(plan["observed_tensor_count"], 912)
        candidate = plan["candidate_selection"]
        self.assertEqual((candidate["family"], candidate["model"]), (q4.FAMILY, "UD-IQ4_XS"))
        self.assertTrue(candidate["custom"])
        self.assertEqual(candidate["setup_args_hint"][-1], str(self.paths[0]))

    def test_split_without_embedded_ple_is_not_accepted(self):
        plan = self.plan(ple_in_first=False)
        self.assertIsNone(plan["candidate_selection"])
        self.assertIn("unrecognized_or_unsupported_model_variant", plan["issues"])


if __name__ == "__main__":
    unittest.main()
