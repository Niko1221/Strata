"""Small real GGUFs. No model download or GPU required."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from gguf_reader import GGUFFile
from strata_gguf import GGUFWriter
from glimmer_inner_lora import prepare


def write(path, tensors, *, adapter=False):
    w = GGUFWriter(path, "muse-glimmer")
    if adapter:
        w.add_string("general.type", "adapter")
        w.add_string("adapter.type", "lora")
        w.add_float32("adapter.lora.alpha", 6.)
    else:
        w.add_uint32("muse-glimmer.block_count", 52)
        w.add_uint32("muse-glimmer.embedding_length", 6656)
    for name, value in tensors.items():
        w.add_tensor(name, value)
    try:
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
    finally:
        w.close()


@unittest.skipUnless(Path("/proc/meminfo").is_file(), "Linux")
class GlimmerProjection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model, self.out, self.a, self.b = [Path(tmp.name) / n for n in ("model", "out", "a", "b")]
        self.x = np.ones((4, 6656), dtype="<f4")
        self.name = "blk.3.attn_q.weight"
        self.key = self.name + ".lora_b"
        self.pair = {self.name + ".lora_a": np.ones((2, 6656), dtype="<f4"),
                     self.key: np.full((4, 2), 2**-13, dtype="<f2")}
        write(self.model, {self.name: self.x, "blk.3.ffn_up.weight": self.x})

    def test_two_updates_round_once_and_only_touch_attention(self):
        raw = self.model.read_bytes()
        for path in (self.a, self.b):
            write(path, self.pair, adapter=True)
        prepare(self.out, self.model, [(self.a, .5), (self.b, .5)])
        result = GGUFFile(self.out)
        self.assertEqual([(t.name, t.type_name) for t in result.tensors], [(self.name, "F16")])
        actual = np.fromfile(self.out, dtype="<f2", offset=result.data_start).reshape(self.x.shape)
        # Each update is below half a ULP. Rounding twice would lose both.
        np.testing.assert_array_equal(actual, (self.x + 6 * 2**-13).astype("<f2"))
        self.assertEqual(self.model.read_bytes(), raw)

    def test_invalid_factors_fail_before_output(self):
        for bad in [None, np.zeros((3, 2), "f"), np.full((4, 2), np.nan, "f")]:
            pair = dict(self.pair)
            if bad is None:
                del pair[self.key]
            else:
                pair[self.key] = bad
            write(self.a, pair, adapter=True)
            with self.assertRaises(ValueError):
                prepare(self.out, self.model, [(self.a, 1)])
            self.assertFalse(self.out.exists())
