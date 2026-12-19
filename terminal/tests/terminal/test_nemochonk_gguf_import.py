"""`strata models import --plan` of a NemoChonk GGUF (Unsloth's UD-Q4_K_XL, AtomicChat's MXFP4_MOE ...): header architecture `nemochonk`, the Tekken v15 tokenizer (gpt2 model, 532,391 merges),
planned as a custom build of the NemoChonk family that runs from the terminal.  Synthetic headers, the way fx/gguf's test_gguf_preflight_big_arrays.py builds them."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unittest import mock

from strata_control import models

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

    def test_unsloth_ud_q4_k_xl_plans_end_to_end(self):
        p = self.write("NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL.gguf", make_gguf(tokens=131_072, merges=NEMOCHONK_MERGES))
        with mock.patch.object(models, "nemochonk_gguf_runs_here", return_value=True):
            plan = models.plan_import(str(p))
        self.assertEqual(plan["file_set_status"], "plausible", plan["issues"])
        self.assertEqual(plan["issues"], [])
        cand = plan["candidate_selection"]
        self.assertEqual((cand["family"], cand["model"], cand["basis"]), ("nemochonk", "UD-Q4_K_XL", "nemochonk_gguf"))
        self.assertTrue(cand["custom"])                                            # a maker's file, not one Strata published
        self.assertEqual(cand["base_family"], "nemochonk")
        self.assertEqual(cand["family_title"], "NemoChonk-Nano-95B-A7B")
        self.assertTrue(cand["launch_only"])
        self.assertEqual(plan["metadata"]["architecture"], "nemochonk")
        self.assertTrue(plan["metadata"]["tokenizer_merges_present"])
        self.assertTrue(any("strata launch --family nemochonk" in m for m in plan["messages"]))

    def test_the_merges_of_the_real_tekken_vocabulary_are_not_refused(self):
        p = self.write("NemoChonk-MXFP4_MOE.gguf", make_gguf(tokens=262_144, merges=NEMOCHONK_MERGES, expert_type=42))
        with mock.patch.object(models, "nemochonk_gguf_runs_here", return_value=True):
            plan = models.plan_import(str(p))
        self.assertEqual(plan["issues"], [])
        self.assertEqual(plan["candidate_selection"]["model"], "MXFP4_MOE")

    def test_a_file_with_no_quant_word_is_a_plain_gguf(self):
        p = self.write("nemochonk-mine.gguf", make_gguf())
        with mock.patch.object(models, "nemochonk_gguf_runs_here", return_value=True):
            self.assertEqual(models.plan_import(str(p))["candidate_selection"]["model"], "GGUF")

    def test_community_gguf_is_not_claimed_ready_on_strata_only_ncx_engine(self):
        p = self.write("NemoChonk-Nano-95B-A7B-IQ2_XXS.gguf", make_gguf(tokens=131_072, merges=NEMOCHONK_MERGES))
        plan = models.plan_import(str(p))
        self.assertIsNone(plan["candidate_selection"])
        self.assertIn("nemochonk_gguf_requires_strata_pack", plan["issues"])
        self.assertFalse(any("runs from the terminal in this release" in m for m in plan["messages"]))

    def test_a_folder_with_the_model_and_its_projector_companions(self):
        self.write("NemoChonk-Nano-95B-A7B-Preview-Q4_K_M.gguf", make_gguf())
        with mock.patch.object(models, "nemochonk_gguf_runs_here", return_value=True):
            plan = models.plan_import(str(self.dir))
        self.assertEqual(plan["candidate_selection"]["model"], "Q4_K_M")
        self.assertEqual(plan["issues"], [])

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
