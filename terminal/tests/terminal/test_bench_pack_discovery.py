"""Offline tests for the standard-benchmark model-pack discovery.

Synthetic fixtures only — no production model files, no server, no inference.
Covers the discovery contract: class policy, determinism, failure behavior, symlink policy,
path containment, duplicate handling, hash sensitivity, and native/single-file regressions.
"""
from __future__ import annotations

import hashlib
import os
import stat
import tempfile
import unittest
from pathlib import Path

from strata_cli import bench_facts


def _write(path: Path, data: bytes = b"model-bytes") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class DiscoverModelFilesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    # -- 1. single-file native model (regression: existing behavior preserved)
    def test_single_file_native_model(self):
        model = _write(self.root / "Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf")
        files, excl, errs = bench_facts.discover_model_files([str(model)])
        self.assertEqual([f.name for f in files], [model.name])
        self.assertEqual(excl, [])
        self.assertEqual(errs, [])

    # -- 2. single-file custom model
    def test_single_file_custom_model(self):
        model = _write(self.root / "model.bin")
        files, _, errs = bench_facts.discover_model_files([str(model)])
        self.assertEqual([f.name for f in files], ["model.bin"])
        self.assertEqual(errs, [])

    # -- 3. custom pack with nested files (weights at any depth)
    def test_nested_weight_files_included(self):
        pack = self.root / "pack"
        _write(pack / "top.bin")
        _write(pack / "sub" / "nested.gguf")
        _write(pack / "sub" / "deep" / "deeper.bin")
        _write(pack / "sub" / "notes.txt")  # nested identity: top-level only
        files, excl, errs = bench_facts.discover_model_files([str(pack)])
        self.assertEqual([f.name for f in files], ["deeper.bin", "nested.gguf", "top.bin"])
        self.assertEqual(errs, [])
        reasons = {Path(e["path"]).name: e["reason"] for e in excl}
        self.assertIn("nested non-weight file", reasons.get("notes.txt", ""))

    # -- 4. custom pack with all expected artifact classes
    def test_full_custom_pack_artifact_classes(self):
        pack = self.root / "pack"
        _write(pack / "dense.bin", b"d" * 64)
        _write(pack / "index.txt", b"index")
        _write(pack / "native_experts.txt", b"experts")
        _write(pack / "compat-bf16.json", b"{}")
        _write(pack / "conversions.json", b"{}")
        tk = pack / "tokenizer"
        _write(tk / "vocab.json", b"{}")
        _write(tk / "chat_template.jinja", b"tpl")
        trunk = _write(self.root / "trunk.gguf")
        files, excl, errs = bench_facts.discover_model_files([str(trunk), str(pack)])
        self.assertEqual([f.name for f in files],
                         ["compat-bf16.json", "conversions.json", "dense.bin", "index.txt",
                          "native_experts.txt", "trunk.gguf"])
        self.assertEqual(errs, [])
        excl_names = {Path(e["path"]).name: e["reason"] for e in excl}
        self.assertIn("tokenizer directory", excl_names.get("tokenizer", ""))

    # -- 5. duplicate references collapse to one entry
    def test_duplicate_references_collapse(self):
        model = _write(self.root / "trunk.gguf")
        files, _, errs = bench_facts.discover_model_files([str(model), str(model), str(model.resolve())])
        self.assertEqual(len(files), 1)
        self.assertEqual(errs, [])

    # -- 6. reordered directory entries -> identical, name-sorted result
    def test_reorder_determinism(self):
        pack = self.root / "pack"
        for name in ("zebra.bin", "alpha.bin", "middle.txt"):
            _write(pack / name)
        f1, _, _ = bench_facts.discover_model_files([str(pack)])
        f2, _, _ = bench_facts.discover_model_files([str(pack)])
        self.assertEqual([f.name for f in f1], [f.name for f in f2])
        self.assertEqual([f.name for f in f1], ["alpha.bin", "middle.txt", "zebra.bin"])

    # -- 7. missing required file -> clear error
    def test_missing_required_file_errors(self):
        missing = self.root / "trunk.gguf"
        files, _, errs = bench_facts.discover_model_files([str(missing)])
        self.assertEqual(files, [])
        self.assertTrue(any("required model file is missing" in e for e in errs), errs)

    # -- 8. unreadable file -> clear error
    def test_unreadable_file_errors(self):
        model = _write(self.root / "model.bin")
        os.chmod(model, 0)
        try:
            if os.access(model, os.R_OK):
                self.skipTest("filesystem ignores permission bits for this user")
            files, _, errs = bench_facts.discover_model_files([str(model)])
        finally:
            os.chmod(model, stat.S_IRUSR | stat.S_IWUSR)
        self.assertEqual(files, [])
        self.assertTrue(any("cannot be read" in e for e in errs), errs)

    # -- 9. unrelated log/cache files excluded with reasons, never hashed
    def test_junk_excluded_with_reasons(self):
        pack = self.root / "pack"
        _write(pack / "model.bin")
        _write(pack / "run.log", b"log")
        _write(pack / "scratch.tmp", b"t")
        _write(pack / "debug.partial", b"p")
        cache = pack / "__pycache__"
        _write(cache / "module.bin", b"cached")
        logs = pack / "logs"
        _write(logs / "server.log", b"log")
        files, excl, errs = bench_facts.discover_model_files([str(pack)])
        self.assertEqual([f.name for f in files], ["model.bin"])
        self.assertEqual(errs, [])
        reasons = {Path(e["path"]).name: e["reason"] for e in excl}
        self.assertEqual(reasons.get("run.log"), "junk suffix")
        self.assertEqual(reasons.get("__pycache__"), "junk directory")
        self.assertEqual(reasons.get("logs"), "junk directory")

    # -- 10. symlinks: inside-root included once; outside-root excluded
    def test_symlink_policy(self):
        pack = self.root / "pack"
        real = _write(self.root / "outside" / "real.bin", b"outside-bytes")
        inside_target = _write(pack / "inside-target.bin")
        (pack / "link-inside.bin").symlink_to(inside_target)
        (pack / "link-outside.bin").symlink_to(real)
        files, excl, errs = bench_facts.discover_model_files([str(pack)])
        names = [f.name for f in files]
        self.assertIn("inside-target.bin", names)
        self.assertNotIn("link-outside.bin", names)  # resolved target outside root -> excluded
        self.assertNotIn("real.bin", names)
        reasons = {Path(e["path"]).name: e["reason"] for e in excl}
        self.assertIn("outside the pack root", reasons.get("link-outside.bin", ""))
        self.assertEqual(errs, [])
        # inside symlink resolves to the same file as its target: one identity, no duplicate
        self.assertEqual(names.count("inside-target.bin"), 1)

    # -- 11. path escaping the pack root via symlinked directory: not traversed
    def test_symlinked_directory_escape_not_traversed(self):
        outside = _write(self.root / "outside-secret" / "secret.bin", b"s")
        pack = self.root / "pack"
        pack.mkdir()
        (pack / "escape").symlink_to(outside.parent, target_is_directory=True)
        files, excl, errs = bench_facts.discover_model_files([str(pack)])
        self.assertEqual(files, [])
        reasons = {Path(e["path"]).name: e["reason"] for e in excl}
        self.assertIn("outside the pack root", reasons.get("escape", ""))

    # -- 12. empty directory -> clear error (no silent partial success)
    def test_empty_directory_errors(self):
        empty = self.root / "empty-pack"
        empty.mkdir()
        files, _, errs = bench_facts.discover_model_files([str(empty)])
        self.assertEqual(files, [])
        self.assertTrue(any("no eligible model files" in e for e in errs), errs)

    # -- 13. content change sensitivity (hash + aggregate identity)
    def test_content_change_sensitivity(self):
        pack = self.root / "pack"
        model = _write(pack / "model.bin", b"version-1")
        f1, _, _ = bench_facts.discover_model_files([str(pack)])
        rows1 = [(f.name, f.stat().st_size, bench_facts.sha256_file(f)) for f in f1]
        m1 = bench_facts.pack_manifest_sha256(rows1)
        model.write_bytes(b"version-2")
        f2, _, _ = bench_facts.discover_model_files([str(pack)])
        rows2 = [(f.name, f.stat().st_size, bench_facts.sha256_file(f)) for f in f2]
        m2 = bench_facts.pack_manifest_sha256(rows2)
        self.assertNotEqual(rows1[0][2], rows2[0][2])
        self.assertNotEqual(m1, m2)
        # name and composition sensitivity too
        rows3 = [("other-name.bin", s, h) for (n, s, h) in rows2]
        self.assertNotEqual(bench_facts.pack_manifest_sha256(rows2), bench_facts.pack_manifest_sha256(rows3))
        self.assertNotEqual(bench_facts.pack_manifest_sha256(rows2), bench_facts.pack_manifest_sha256(rows2[:0]))

    # -- 14. same basename in different directories -> ambiguous identity error
    def test_basename_collision_errors(self):
        a = self.root / "pack-a"
        b = self.root / "pack-b"
        _write(a / "model.bin", b"a-bytes")
        _write(b / "model.bin", b"b-bytes")
        files, _, errs = bench_facts.discover_model_files([str(a), str(b)])
        self.assertTrue(any("ambiguous model identity" in e for e in errs), errs)
        self.assertLessEqual(len(files), 1)  # at most one survives; the collision is loud

    # -- determinism across input order and cwd independence
    def test_input_order_and_cwd_independence(self):
        pack = self.root / "pack"
        model = _write(pack / "model.bin")
        out1, _, _ = bench_facts.discover_model_files([str(model), str(pack)])
        out2, _, _ = bench_facts.discover_model_files([str(pack), str(model)])
        self.assertEqual([f.name for f in out1], [f.name for f in out2])
        cwd = os.getcwd()
        try:
            os.chdir(tempfile.gettempdir())
            out3, _, _ = bench_facts.discover_model_files([str(model), str(pack)])
        finally:
            os.chdir(cwd)
        self.assertEqual([f.name for f in out1], [f.name for f in out3])

    # -- manifest algorithm reproducibility (independent reimplementation)
    def test_manifest_algorithm_reproducible(self):
        rows = [("b.bin", 2, hashlib.sha256(b"bb").hexdigest()),
                ("a.bin", 1, hashlib.sha256(b"a").hexdigest())]
        canonical = "a.bin\t1\t%s\nb.bin\t2\t%s\n" % (rows[1][2], rows[0][2])
        expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        self.assertEqual(bench_facts.pack_manifest_sha256(rows), expected)

    # -- option-value strings are ignored (no false errors)
    def test_non_file_strings_ignored(self):
        files, excl, errs = bench_facts.discover_model_files(["auto", "4096", "int8", "512"])
        self.assertEqual(files, [])
        self.assertEqual(excl, [])
        self.assertEqual(errs, [])

    # -- legacy model_files_from behavior preserved (regression)
    def test_legacy_model_files_from_unchanged(self):
        model = _write(self.root / "m.gguf")
        out = bench_facts.model_files_from([str(model), "auto", str(self.root / "missing.gguf")])
        self.assertEqual([f.name for f in out], ["m.gguf"])

    # -- split-GGUF sibling discovery preserved (regression: a named shard must bring its siblings)
    def test_split_gguf_sibling_discovery(self):
        shard2 = _write(self.root / "Sample-35B-A3B-TEST-00002-of-00002.gguf")
        _write(self.root / "Sample-35B-A3B-TEST-00001-of-00002.gguf")
        files, _, errs = bench_facts.discover_model_files([str(shard2)])
        self.assertEqual([f.name for f in files],
                         ["Sample-35B-A3B-TEST-00001-of-00002.gguf",
                          "Sample-35B-A3B-TEST-00002-of-00002.gguf"])
        self.assertEqual(errs, [])


if __name__ == "__main__":
    unittest.main()