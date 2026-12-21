"""`strata models import --plan` of a NemoChonk GGUF (#10327): the shipped ncx engine reads Strata's `.strata` Compact/Ultra packs only, so community NemoChonk GGUFs (UD-Q4_K_XL, MXFP4_MOE,
IQ2_XXS, UD-IQ2_XXS ...) are rejected cleanly with `nemochonk_gguf_unsupported` and a plain message pointing to Strata's `.strata` packs."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import models, nemochonk_family as F

NEMOCHONK_MERGES = 532_391


def _string(value: str) -> bytes:
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def _string_array(count: int, element: str = "a b") -> bytes:
    return struct.pack("<IQ", 8, count) + _string(element) * count


def make_gguf(*, architecture: str = "nemochonk", tokens: int = 1, merges: int = 1, pre: str | None = "tekken", expert_type: int = 12, tokenizer_model: str = "gpt2") -> bytes:
    """A GGUF v3 shard: the metadata, one expert tensor (Q4_K = 256 elements, 144 bytes; type 12) and its payload."""
    pairs = [("general.architecture", 8, _string(architecture)), ("tokenizer.ggml.model", 8, _string(tokenizer_model)),
             ("tokenizer.ggml.tokens", 9, _string_array(tokens, "t")), ("tokenizer.ggml.merges", 9, _string_array(merges))]
    if pre:
        pairs.append(("tokenizer.ggml.pre", 8, _string(pre)))
    header = (b"GGUF" + struct.pack("<IQQ", 3, 1, len(pairs)) +
              b"".join(_string(key) + struct.pack("<I", kind) + value for key, kind, value in pairs))
    geom = {12: (256, 144), 8: (32, 34), 42: (64, 18)}
    elements, payload = geom[expert_type]
    header += _string("blk.0.ffn_gate_exps.weight") + struct.pack("<IQIQ", 1, elements, expert_type, 0)
    return header + b"\x00" * (-len(header) % 32) + b"\x00" * payload


class Import(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)

    def write(self, name: str, data: bytes) -> Path:
        p = self.dir / name
        p.write_bytes(data)
        return p

    def test_unsloth_ud_q4_k_xl_is_rejected_with_strata_pack_guidance(self):
        p = self.write("NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL.gguf", make_gguf(tokens=131_072, merges=NEMOCHONK_MERGES))
        plan = models.plan_import(str(p))
        self.assertIsNone(plan["candidate_selection"])
        self.assertEqual(plan["issues"], ["nemochonk_gguf_unsupported"])
        self.assertEqual(plan["file_set_status"], "invalid_or_incomplete")
        self.assertEqual(plan["metadata"]["architecture"], "nemochonk")
        self.assertTrue(plan["metadata"]["tokenizer_merges_present"])
        self.assertTrue(any(".strata" in m and "Compact" in m and "Ultra" in m for m in plan["messages"]))
        self.assertIn(F.GGUF_UNSUPPORTED_WORDS, plan["plain_issues"])

    def test_iq2_xxs_and_mxfp4_ggufs_are_rejected_cleanly(self):
        for fname, etype in (
            ("NemoChonk-Nano-95B-A7B-IQ2_XXS.gguf", 12),
            ("NemoChonk-Nano-95B-A7B-UD-IQ2_XXS.gguf", 12),
            ("NemoChonk-MXFP4_MOE.gguf", 42),
            ("nemochonk-mine.gguf", 12),
        ):
            p = self.write(fname, make_gguf(tokens=262_144, merges=NEMOCHONK_MERGES, expert_type=etype))
            plan = models.plan_import(str(p))
            self.assertIsNone(plan["candidate_selection"], fname)
            self.assertEqual(plan["issues"], ["nemochonk_gguf_unsupported"], fname)

    def test_a_folder_with_a_nemochonk_gguf_is_rejected(self):
        self.write("NemoChonk-Nano-95B-A7B-Preview-Q4_K_M.gguf", make_gguf())
        plan = models.plan_import(str(self.dir))
        self.assertIsNone(plan["candidate_selection"])
        self.assertEqual(plan["issues"], ["nemochonk_gguf_unsupported"])

    def test_other_architectures_are_still_refused(self):
        p = self.write("x-Q4_K_M.gguf", make_gguf(architecture="llama"))
        plan = models.plan_import(str(p))
        self.assertIsNone(plan["candidate_selection"])
        self.assertTrue(plan["issues"])

    def test_a_tokenizer_that_is_not_bpe_is_refused(self):
        p = self.write("NemoChonk-Q4_K_M.gguf", make_gguf(tokenizer_model="llama"))
        self.assertIn("unsupported_or_incomplete_tokenizer_metadata", models.plan_import(str(p))["issues"])


if __name__ == "__main__":
    unittest.main()
