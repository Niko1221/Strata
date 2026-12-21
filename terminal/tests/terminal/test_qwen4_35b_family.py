"""MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF is listed as a q4_lite shape model.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest terminal/tests/terminal/test_qwen4_35b_family.py -q

The geometry of this model is Flash-Next's q4_lite shape (40 layers, 2048 hidden,
16/2 heads, 256 experts top-8), so it runs on the strata-q4-lite component. These
tests pin the catalog entry and the download pins; they do not claim that an
engine ran the weights.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

from strata_control import qwen4_35b

ROOT = Path(__file__).resolve().parents[3]


class Pins(unittest.TestCase):
    def test_every_quant_file_is_pinned_by_exact_size_and_sha256(self):
        self.assertTrue(qwen4_35b.FILES)
        for q in qwen4_35b.ORDER:
            names = qwen4_35b.file_names(q)
            self.assertEqual(len(names), qwen4_35b.BUILDS[q][1], q)
            for name in names:
                self.assertIn(name, qwen4_35b.FILES, q)
                size, sha = qwen4_35b.FILES[name]
                self.assertGreater(size, 0, name)
                self.assertRegex(sha, r"^[0-9a-f]{64}$", name)

    def test_shard_templates_name_the_pinned_files_in_order(self):
        for q in qwen4_35b.ORDER:
            tpl, shards, _, _ = qwen4_35b.BUILDS[q]
            if shards == 1:
                self.assertNotIn("{i}", tpl, q)
            else:
                self.assertEqual([tpl.format(i=i) for i in range(1, shards + 1)], qwen4_35b.file_names(q), q)

    def test_the_revision_is_a_pinned_commit(self):
        self.assertRegex(qwen4_35b.REVISION, r"^[0-9a-f]{40}$")


class Catalog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sys
        sys.path.insert(0, str(ROOT / "terminal"))
        import setup  # noqa: PLC0415 - the catalog under test
        cls.setup = setup

    def test_family_is_a_q4_lite_shape_that_runs_without_a_vision_reader_or_drafter(self):
        fam = self.setup.FAMILIES[qwen4_35b.FAMILY]
        self.assertEqual(fam["shape"], "q4_lite")
        self.assertEqual(fam["arch"], "qwen4exp")
        self.assertEqual(fam["drafter"], "none")
        self.assertFalse(fam["vision"])
        self.assertNotIn("mmproj", fam)

    def test_every_size_names_the_shape_engine_and_not_the_strata_engine(self):
        for q in qwen4_35b.ORDER:
            row = self.setup.MODELS[self.setup.qwen4_model_key(q)]
            self.assertEqual(row["families"], (qwen4_35b.FAMILY,), q)
            self.assertNotIn("engine", row, q)
            self.assertTrue(row["budget"], q)

    def test_q8_names_are_distinct(self):
        self.assertNotEqual(self.setup.qwen4_model_key("Q8_0"), "Q8_0")
        self.assertEqual(self.setup.MODELS["Q8_0"]["families"], ("unsloth",))

    def test_download_folder_is_the_pinned_commit(self):
        fam = self.setup.FAMILIES[qwen4_35b.FAMILY]
        for q in qwen4_35b.ORDER:
            self.assertIn(f"/resolve/{qwen4_35b.REVISION}/", fam["hf"].format(q=q), q)

    def test_setup_pins_the_files_where_download_looks_them_up(self):
        self.assertEqual(self.setup.HF_REVISIONS[qwen4_35b.REPO], qwen4_35b.REVISION)
        for name, pin in qwen4_35b.FILES.items():
            self.assertEqual(self.setup.REPO_PINS[qwen4_35b.REPO][name], pin, name)


class Geometry(unittest.TestCase):
    def test_the_shape_matches_the_existing_q4_lite_compiled_geometry(self):
        header = (ROOT / "engine" / "include" / "strata" / "core" / "geometries" / "q4_lite.hpp").read_text(encoding="utf-8")
        for field, value in (("n_embd", 2048), ("n_layers", 40), ("n_head", 16), ("n_head_kv", 2),
                             ("ssm_v_heads", 32), ("hc_lr", 256), ("n_expert", 256),
                             ("n_expert_used", 8), ("n_ff", 512)):
            self.assertRegex(header, rf"g\.{field}\s*=\s*{value}\s*;", field)


if __name__ == "__main__":
    unittest.main()
