"""Xing4.0-29B-A4B's family data and the import candidate built from its GGUF header."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from strata_control import custom_models, models, xing4_family


class Xing4FamilyTests(unittest.TestCase):
    def test_the_official_file_is_pinned(self):
        self.assertEqual(xing4_family.FAMILY, "xing4-29b-a4b")
        self.assertEqual(xing4_family.ARCH, "xing4_0")
        self.assertEqual(xing4_family.file_of("Q6_K"), "xing4_0-29b-q6_k.gguf")
        self.assertEqual(xing4_family.files_of("Q6_K"), ["xing4_0-29b-q6_k.gguf"])
        size, sha = xing4_family.FILES["xing4_0-29b-q6_k.gguf"]
        self.assertEqual(size, 26_876_812_000)
        self.assertEqual(len(sha), 64)
        self.assertEqual(xing4_family.size_of("xing4_0-29b-q6_k.gguf"), size)
        self.assertEqual(xing4_family.sha256_of("xing4_0-29b-q6_k.gguf"), sha)

    def test_only_the_checked_build_is_offered(self):
        with self.assertRaises(KeyError):
            xing4_family.files_of("Q4_K")

    def test_the_display_and_tag_tables_know_the_family(self):
        self.assertEqual(custom_models.FAMILY_TAGS["xing4-29b-a4b"], "xing4-29b-a4b-")
        self.assertEqual(custom_models.DISPLAY_FAMILY["xing4-29b-a4b"], "Xing4.0-29B-A4B")
        self.assertIn("xing4-29b-a4b", custom_models.SUPPORTED_FAMILIES)

    def test_sources_and_released_switch(self):
        with tempfile.TemporaryDirectory() as td:
            shipped = Path(td) / "xing4-sources.json"
            shipped.write_text(json.dumps({"released": False, "sources": ["https://example.invalid/{file}"]}), encoding="utf-8")
            self.assertEqual(xing4_family.sources(env={}, shipped=shipped), [])
            self.assertIsNone(xing4_family.url_of("xing4_0-29b-q6_k.gguf", env={}, shipped=shipped))
            self.assertFalse(xing4_family.released(shipped))
            self.assertEqual(xing4_family.sources(env={"STRATA_XING4_SOURCE": "https://mirror.invalid/{file}"}, shipped=shipped),
                             ["https://mirror.invalid/{file}"])
            self.assertEqual(xing4_family.url_of("xing4_0-29b-q6_k.gguf", env={"STRATA_XING4_SOURCE": "https://mirror.invalid/{file}"},
                                                 shipped=shipped),
                             "https://mirror.invalid/xing4_0-29b-q6_k.gguf")
            shipped.write_text(json.dumps({"released": True, "sources": ["https://mirror.invalid/models"]}), encoding="utf-8")
            self.assertTrue(xing4_family.released(shipped))
            self.assertEqual(xing4_family.url_of("xing4_0-29b-q6_k.gguf", env={}, shipped=shipped),
                             "https://mirror.invalid/models/xing4_0-29b-q6_k.gguf")

    def test_the_local_file_is_found_by_name_and_size(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "xing4_0-29b-q6_k.gguf"
            p.write_bytes(b"x" * 8)
            self.assertEqual(xing4_family.local_files(td), {})
            with open(p, "r+b") as f:                     # a sparse file of the published size, no disk cost
                f.truncate(xing4_family.size_of(p.name))
            self.assertEqual(xing4_family.local_files(td), {p.name: p})

    def test_the_engine_marker_is_read_from_the_binary(self):
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "strata"
            exe.write_bytes(b"no marker here")
            self.assertFalse(xing4_family.engine_has_xing4(exe))
            exe.write_bytes(b"..." + xing4_family.ENGINE_MARKER + b"...")
            self.assertTrue(xing4_family.engine_has_xing4(exe))
            self.assertFalse(xing4_family.engine_has_xing4(None))

    def test_the_import_candidate_names_the_published_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "xing4_0-29b-q6_k.gguf"
            p.write_bytes(b"x")
            size = xing4_family.size_of(p.name)
            notes = []
            candidate = models._xing4_candidate([p], size, notes)
            self.assertEqual((candidate["family"], candidate["model"]), ("xing4-29b-a4b", "Q6_K"))
            self.assertEqual(candidate["basis"], "published_file_name")
            self.assertEqual(candidate["expected_expert_types"], ["Q6_K"])
            self.assertEqual(notes, [])
            other = models._xing4_candidate([p], size - 1, notes)
            self.assertEqual(other["basis"], "xing4_0_layout")
            self.assertEqual(len(notes), 1)
            self.assertIn("published file is", notes[0])
            self.assertIsNone(models._xing4_candidate([p, p], size, []))

    def test_the_scan_knows_the_architecture(self):
        from strata_control import model_scan
        self.assertIn(xing4_family.ARCH, model_scan.KNOWN_ARCHS)


if __name__ == "__main__":
    unittest.main()
