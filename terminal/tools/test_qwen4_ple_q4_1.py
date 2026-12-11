"""Round-trip a Q4_1 PLE shard through the Q5_1 preparation path."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from _paths import gguf_lib
from qwen4_ple_q4_1 import convert
import strata_quants


class PleView(unittest.TestCase):
    def test_decoded_values_and_shape_are_preserved(self):
        gguf = gguf_lib()
        q = gguf.GGMLQuantizationType
        blocks = np.random.default_rng(42).integers(0, 256, (128, 20), dtype=np.uint8)
        blocks[:, :4] = np.array([0.25, -2.0], dtype="<f2").view(np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            src, dst = (Path(folder) / name for name in ("source.gguf", "view.gguf"))
            writer = gguf.GGUFWriter(str(src), arch="qwen4exp")
            writer.add_tensor("per_layer_token_embd.weight", blocks, raw_dtype=q.Q4_1)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            convert(src, dst)
            tensor, = gguf.GGUFReader(str(dst)).tensors
            self.assertEqual(tensor.tensor_type, q.Q5_1)
            np.testing.assert_array_equal(tensor.shape, [32, 128])
            np.testing.assert_array_equal(strata_quants.dequantize(tensor.data, q.Q5_1),
                                          strata_quants.dequantize(blocks, q.Q4_1))
