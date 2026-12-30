"""CUDA integration test. Set NCX_TEST_BIN and NCX_TEST_ULTRA to the ncx executable and Ultra pack."""

import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest


@unittest.skipUnless(os.getenv("NCX_TEST_BIN") and os.getenv("NCX_TEST_ULTRA"), "needs ncx and an Ultra pack")
class PrefillPrefix(unittest.TestCase):
    def test_shared_rows_across_dense_and_sparse_windows(self):
        # Exercise different projection shapes, including a short last logits tile.
        # The suffix changes before the short prompt ends, so comparing the whole
        # short output would also compare unrelated positions.
        tokens = [1, 3] + [1000 + (i * 137) % 17011 for i in range(2395)]
        inputs = {
            "short": tokens[:84],
            "dense": tokens[:632] + tokens[811:834],
            "sparse": tokens,
            "changed": tokens[:84] + tokens[945:1516],
        }
        env = dict(os.environ, NCX_PREFILL_NO_SPLIT_K="1")
        env.pop("NCX_PP_CHUNK", None)
        env.pop("NCX_TMAX", None)
        with tempfile.TemporaryDirectory() as tmp:
            prompts = Path(tmp) / "prompts.json"
            prompts.write_text(json.dumps([{"id": name, "ids": ids} for name, ids in inputs.items()]))
            subprocess.run([
                env["NCX_TEST_BIN"], "golden", "--model", env["NCX_TEST_ULTRA"], "--prompts", str(prompts),
                "--out", tmp, "--ctx", "4096", "--tmax", "512", "--kv", "bf16", "--vram-reserve-mib", "2048",
            ], env=env, check=True, timeout=600)
            # ncx golden writes the count followed by LSE, 64 IDs, 64 scores and
            # 64 teacher-selected scores per token. Compare the actual predictions.
            row = struct.Struct("<f64i64f64f")
            outputs = {}
            for name, ids in inputs.items():
                data = (Path(tmp) / (name + ".bin")).read_bytes()
                self.assertEqual(struct.unpack_from("<i", data)[0], len(ids))
                self.assertEqual(len(data), 4 + row.size * len(ids))
                outputs[name] = [record[:129] for record in row.iter_unpack(data[4:])]
                self.assertTrue(all(math.isfinite(r[0]) for r in outputs[name]))
        for left, right, common in (("short", "sparse", 84), ("dense", "sparse", 632), ("dense", "changed", 84)):
            for i in range(common):
                self.assertEqual(outputs[left][i], outputs[right][i], f"{left} vs {right} at token {i}")
        self.assertNotEqual(outputs["dense"][84], outputs["changed"][84])


if __name__ == "__main__":
    unittest.main()
