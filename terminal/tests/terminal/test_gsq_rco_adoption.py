"""Adopting a downloaded GSQ-RCO pack: the per-layer n-gram table is a helper, not a second model (#8670).

The table is published as a file of its own (Unsloth `engram/`, ISTA `-ngram-Q8_0.gguf`), shard 1 declares two files, and
setup writes the prepared `trunk40-<quant>.gguf` back into the model folder. Without these rules a hand-downloaded pack
cannot be adopted with `--model-path`: the folder reads as two or three models and the missing shard 2 blocks it.
"""
from __future__ import annotations

import shutil
import struct
import tempfile
import unittest
from pathlib import Path

from strata_control import models, qwen4_family


def write_gguf(path: Path, tensors: tuple[str, ...] = (), metadata: dict | None = None, version: int = 3) -> Path:
    """A minimal valid GGUF v3 header with named tensors (no payload): enough for the header reader."""
    buf = bytearray(b"GGUF")
    kv = metadata or {}
    buf += struct.pack("<IQQ", version, len(tensors), len(kv))

    def put_str(text: str) -> None:
        raw = text.encode("utf-8")
        buf.extend(struct.pack("<Q", len(raw)))
        buf.extend(raw)

    for key, value in kv.items():
        put_str(key)
        if isinstance(value, str):
            buf += struct.pack("<I", 8)
            put_str(value)
        else:
            buf += struct.pack("<II", 4, int(value))
    for name in tensors:                                # one 2-element F32 tensor each, at a shared offset
        put_str(name)
        buf += struct.pack("<I", 1) + struct.pack("<Q", 2) + struct.pack("<I", 0) + struct.pack("<Q", 0)
    path.write_bytes(bytes(buf))
    return path


class PleTableIsAHelper(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="gsq-adopt-"))
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)

    def test_a_table_only_gguf_is_not_a_model(self):
        table = write_gguf(self.d / "Qwen4-35B-A3B-ngram-Q8_0.gguf",
                           ("per_layer_token_embd.weight",),
                           {"general.architecture": "qwen4exp"})
        model = write_gguf(self.d / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                           ("blk.0.attn_q.weight", "per_layer_token_embd.weight"),
                           {"general.architecture": "qwen4exp"})
        self.assertTrue(models._is_ple_table(table))
        self.assertFalse(models._is_ple_table(model))

    def test_the_table_joins_the_model_set_and_the_prepared_view_is_ignored(self):
        shard1 = write_gguf(self.d / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                            ("blk.0.attn_q.weight",))
        table = write_gguf(self.d / "Qwen4-35B-A3B-ngram-Q8_0.gguf", ("per_layer_token_embd.weight",))
        trunk = write_gguf(self.d / "trunk40-GSQ-RCO-IQ3_XXS.gguf", ("blk.0.attn_q.weight",))
        groups = models._split_groups([shard1, table, trunk])
        self.assertEqual(len(groups), 1, "one model, not two or three")
        members = next(iter(groups.values()))
        self.assertEqual([p.name for p in members[:1]], [shard1.name])
        self.assertIn(table.name, [p.name for p in members], "the table belongs to this set, not to a set of its own")
        self.assertNotIn(trunk.name, [p.name for p in members])

    def test_the_pinned_shard_one_name_resolves_the_build(self):
        name, size, _sha = qwen4_family.gguf_files("GSQ-RCO-IQ3_XXS")["shard1"]
        self.assertEqual(qwen4_family.build_for_shard1(name, size), "GSQ-RCO-IQ3_XXS")
        self.assertIsNone(qwen4_family.build_for_shard1(name, size - 1), "a wrong size is not this build")
        self.assertIsNone(qwen4_family.build_for_shard1("Qwen4-35B-A3B-unknown-00001-of-00002.gguf", size))


class ShardSlots(unittest.TestCase):
    """The completeness rule a table may bend, and the gaps it may not (#8670)."""

    def test_the_published_two_shard_shape_is_covered_by_the_table(self):
        self.assertEqual(models._shard_slots_covered(2, {1}, 1), {1, 2})

    def test_other_gaps_stay_gaps(self):
        self.assertEqual(models._shard_slots_covered(3, {1, 2}, 1), {1, 2})       # a 3-shard set missing 3 is incomplete
        self.assertEqual(models._shard_slots_covered(3, {1}, 1), {1})
        self.assertEqual(models._shard_slots_covered(2, {1}, 0), {1})             # no table: shard 2 is really missing
        self.assertEqual(models._shard_slots_covered(2, {1, 2}, 0), {1, 2})       # a complete set needs no help


if __name__ == "__main__":
    unittest.main()
